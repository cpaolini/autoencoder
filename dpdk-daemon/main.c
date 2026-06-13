/* SPDX-License-Identifier: BSD-3-Clause */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>

#include <sys/socket.h>
#include <sys/un.h>

#include <rte_common.h>
#include <rte_eal.h>
#include <rte_ethdev.h>
#include <rte_mbuf.h>
#include <rte_ether.h>
#include <rte_ip.h>
#include <rte_byteorder.h>
#include <rte_cycles.h>

#define RX_RING_SIZE 1024
#define NUM_MBUFS 8191
#define MBUF_CACHE_SIZE 250
#define BURST_SIZE 32

#define SOCKET_PATH "/tmp/dpdk_socket"

/* Matches FEATURE_KEYS in live_train_encoder.py */
static const char *KEY_NOT_IPV4_IPV6 = "_not_ipv4_ipv6";
static const char *KEY_ARP          = "_arp";
static const char *KEY_UDP          = "_udp";
static const char *KEY_IPV6         = "_ipv6";
static const char *KEY_IPV4         = "_ipv4";
static const char *KEY_ICMP         = "_icmp";
static const char *KEY_TCP          = "_tcp";
static const char *KEY_FRAME_BIN    = "_frame_bin";

/* Simple “frame size bin” count: 0..6 by size ranges */
static inline uint64_t
frame_bin(uint32_t len)
{
    if (len <= 64)   return 0;
    if (len <= 128)  return 1;
    if (len <= 256)  return 2;
    if (len <= 512)  return 3;
    if (len <= 1024) return 4;
    if (len <= 1518) return 5;
    return 6;
}

struct counters {
    uint64_t not_ipv4_ipv6;
    uint64_t arp;
    uint64_t udp;
    uint64_t ipv6;
    uint64_t ipv4;
    uint64_t icmp;
    uint64_t tcp;
    uint64_t frame_bin_sum; /* sum of per-packet bin indices; cheap signal */
};

static void
counters_reset(struct counters *c)
{
    memset(c, 0, sizeof(*c));
}

static void
classify_packet(const struct rte_mbuf *m, struct counters *c)
{
    const uint8_t *data = rte_pktmbuf_mtod(m, const uint8_t *);
    uint32_t pkt_len = rte_pktmbuf_pkt_len(m);
    if (pkt_len < sizeof(struct rte_ether_hdr)) return;

    const struct rte_ether_hdr *eth = (const struct rte_ether_hdr *)data;
    uint16_t etype = rte_be_to_cpu_16(eth->ether_type);

    c->frame_bin_sum += frame_bin(pkt_len);

    if (etype == RTE_ETHER_TYPE_ARP) {
        c->arp++;
        return;
    }

    if (etype == RTE_ETHER_TYPE_IPV6) {
        c->ipv6++;
        return;
    }

    if (etype == RTE_ETHER_TYPE_IPV4) {
        c->ipv4++;
        if (pkt_len < sizeof(struct rte_ether_hdr) + sizeof(struct rte_ipv4_hdr))
            return;

        const struct rte_ipv4_hdr *ip4 =
            (const struct rte_ipv4_hdr *)(data + sizeof(struct rte_ether_hdr));
        uint8_t proto = ip4->next_proto_id;

        if (proto == IPPROTO_ICMP) c->icmp++;
        else if (proto == IPPROTO_UDP) c->udp++;
        else if (proto == IPPROTO_TCP) c->tcp++;
        return;
    }

    c->not_ipv4_ipv6++;
}

static int
connect_unix_socket(void)
{
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        fprintf(stderr, "socket(AF_UNIX) failed: %s\n", strerror(errno));
        return -1;
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, SOCKET_PATH, sizeof(addr.sun_path) - 1);

    /* Retry connect until python server is ready */
    for (int i = 0; i < 50; i++) {
        if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
            return fd;
        }
        usleep(100 * 1000); /* 100ms */
    }

    fprintf(stderr, "Failed to connect to %s (is live_train_encoder.py running?)\n", SOCKET_PATH);
    close(fd);
    return -1;
}

static int
port_init(uint16_t port, struct rte_mempool *mbuf_pool)
{
    struct rte_eth_conf port_conf;
    memset(&port_conf, 0, sizeof(port_conf));
    port_conf.rxmode.mq_mode = RTE_ETH_MQ_RX_NONE;

    int ret = rte_eth_dev_configure(port, 1, 0, &port_conf);
    if (ret < 0) return ret;

    ret = rte_eth_rx_queue_setup(port, 0, RX_RING_SIZE,
                                 rte_eth_dev_socket_id(port), NULL, mbuf_pool);
    if (ret < 0) return ret;

    ret = rte_eth_dev_start(port);
    if (ret < 0) return ret;

    rte_eth_promiscuous_enable(port);

    struct rte_eth_link link;
    rte_eth_link_get_nowait(port, &link);
    printf("Port %u link: %s %u Mbps\n", port, link.link_status ? "UP" : "DOWN", link.link_speed);

    return 0;
}

int main(int argc, char **argv)
{
    int ret = rte_eal_init(argc, argv);
    if (ret < 0) rte_exit(EXIT_FAILURE, "EAL init failed\n");

    uint16_t nb_ports = rte_eth_dev_count_avail();
    if (nb_ports < 1) rte_exit(EXIT_FAILURE, "No DPDK ports available\n");
    printf("DPDK reports %u port(s) available\n", nb_ports);

    struct rte_mempool *mbuf_pool = rte_pktmbuf_pool_create(
        "MBUF_POOL",
        NUM_MBUFS * nb_ports,
        MBUF_CACHE_SIZE,
        0,
        RTE_MBUF_DEFAULT_BUF_SIZE,
        rte_socket_id()
    );
    if (!mbuf_pool) rte_exit(EXIT_FAILURE, "mbuf pool create failed\n");

    /* Use the first available port (you are allowlisting 41:00.1 so this is safe) */
    uint16_t port = 0;
    if (port_init(port, mbuf_pool) < 0)
        rte_exit(EXIT_FAILURE, "Port init failed\n");

    int sockfd = connect_unix_socket();
    if (sockfd < 0)
        rte_exit(EXIT_FAILURE, "Socket connect failed\n");

    printf("Connected to %s, starting capture...\n", SOCKET_PATH);

    struct counters c;
    counters_reset(&c);

    uint64_t hz = rte_get_timer_hz();
    uint64_t last = rte_get_timer_cycles();

    while (1) {
        struct rte_mbuf *bufs[BURST_SIZE];
        uint16_t nb_rx = rte_eth_rx_burst(port, 0, bufs, BURST_SIZE);
        if (nb_rx) {
            for (uint16_t i = 0; i < nb_rx; i++) {
                classify_packet(bufs[i], &c);
                rte_pktmbuf_free(bufs[i]);
            }
        }

        uint64_t now = rte_get_timer_cycles();
        if (now - last >= hz) {
            char line[512];
            int n = snprintf(line, sizeof(line),
                "{\"%s\":%" PRIu64 ",\"%s\":%" PRIu64 ",\"%s\":%" PRIu64 ",\"%s\":%" PRIu64
                ",\"%s\":%" PRIu64 ",\"%s\":%" PRIu64 ",\"%s\":%" PRIu64 ",\"%s\":%" PRIu64 "}\n",
                KEY_NOT_IPV4_IPV6, c.not_ipv4_ipv6,
                KEY_ARP,          c.arp,
                KEY_UDP,          c.udp,
                KEY_IPV6,         c.ipv6,
                KEY_IPV4,         c.ipv4,
                KEY_ICMP,         c.icmp,
                KEY_TCP,          c.tcp,
                KEY_FRAME_BIN,    c.frame_bin_sum
            );

            if (n > 0) {
                ssize_t w = write(sockfd, line, (size_t)n);
                if (w < 0) {
                    fprintf(stderr, "Socket write failed: %s\n", strerror(errno));
                    break;
                }
            }

            counters_reset(&c);
            last = now;
        }
    }

    close(sockfd);
    rte_eth_dev_stop(port);
    rte_eth_dev_close(port);
    rte_eal_cleanup();
    return 0;
}
