/*
 * run-libkrun: boot an AIRT-OS kernel and initramfs (or a directory as the
 * root) under libkrun on macOS (Hypervisor.framework). A thin front for
 * libkrun's C API; os-image/run-libkrun.sh builds it, signs it and passes
 * these options.
 *
 *   -k KERNEL -f FORMAT   kernel file and its libkrun format number
 *                         (2 = PE with gzip, i.e. an arm64 EFI zboot vmlinuz;
 *                         0 = raw Image). Without -k: libkrunfw's own kernel.
 *   -i INITRAMFS          initramfs (with -k only)
 *   -c CMDLINE            kernel command line (with -k only)
 *   -K                    with -k: append " airt.kaslr_seed=<16 hex digits>"
 *                         to the command line, a fresh random seed for this
 *                         boot (for the AIRT kernel's KASLR, which finds no
 *                         other seed under libkrun on macOS; the kernel
 *                         overwrites it with zeros). Never printed.
 *   -r DIR                DIR as the root file system (virtio-fs)
 *   -x PATH               with -r: run PATH under libkrun's own init
 *   -n                    with -r: no libkrun init in the root (the root's
 *                         /init.krun is the kernel's init)
 *   -d ID:PATH:ro|rw      a raw disk (repeatable; vda, vdb, ... in order)
 *   -m MiB  -p CPUS       memory and vCPUs
 *   -P HOST:GUEST         TSI port map (repeatable); no -P: no port exposed
 *   -S PATH               a virtio-net card on a passt-style stream socket
 *                         (4-byte length, then the frame) at PATH
 *   -l FILE               console to FILE (stdin ignored)
 *   -s                    the console on a serial port (ttyS0) instead of
 *                         virtio-console (hvc0): for a kernel whose
 *                         virtio-mmio is a module (Alpine's), which can only
 *                         reach hvc0 after its init has loaded that module
 *   -D FILE               write libkrunfw's kernel (raw Image) to FILE, exit
 *   -g SHM_MiB            a virtio-gpu device for Vulkan through Venus only
 *                         (virglrenderer, MoltenVK on the Mac; no virgl
 *                         OpenGL), with a host window of SHM_MiB MiB of
 *                         guest-physical address space where the guest's
 *                         host-visible GPU memory (blobs) is mapped.
 *                         Without -g: no GPU device
 *   -v LEVEL              libkrun log level 0-5 (default 1)
 */
#define __STDC_WANT_LIB_EXT1__ 1 /* memset_s */
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <libkrun.h>

#define MAX_LIST 16

static void die(const char *what, int err) {
    fprintf(stderr, "run-libkrun: %s: %s\n", what, err < 0 ? strerror(-err) : "failed");
    exit(2);
}

static void check(int32_t rc, const char *what) {
    if (rc < 0) die(what, rc);
}

/* libkrunfw's kernel, as libkrun itself gets it, written to a file. */
static int dump_krunfw(const char *out) {
    void *h = dlopen("/opt/homebrew/opt/libkrunfw/lib/libkrunfw.5.dylib", RTLD_NOW);
    if (!h) h = dlopen("libkrunfw.5.dylib", RTLD_NOW);
    if (!h) { fprintf(stderr, "run-libkrun: libkrunfw not found: %s\n", dlerror()); return 2; }
    char *(*get)(uint64_t *, uint64_t *, size_t *) = dlsym(h, "krunfw_get_kernel");
    if (!get) { fprintf(stderr, "run-libkrun: krunfw_get_kernel missing\n"); return 2; }
    uint64_t load = 0, entry = 0; size_t size = 0;
    char *k = get(&load, &entry, &size);
    int fd = open(out, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror(out); return 2; }
    size_t done = 0;
    while (done < size) {
        ssize_t n = write(fd, k + done, size - done);
        if (n <= 0) { perror("write"); return 2; }
        done += (size_t)n;
    }
    close(fd);
    fprintf(stderr, "run-libkrun: libkrunfw kernel: %zu bytes, load 0x%llx, entry 0x%llx -> %s\n",
            size, (unsigned long long)load, (unsigned long long)entry, out);
    return 0;
}

int main(int argc, char **argv) {
    const char *kernel = NULL, *initramfs = NULL, *cmdline = NULL, *root = NULL;
    const char *exec_path = NULL, *logfile = NULL, *net_stream = NULL;
    int format = 2, no_init = 0, serial = 0, mem = 2048, cpus = 4, loglevel = 1;
    int kaslr_seed = 0;
    long gpu_shm_mib = 0;
    const char *disks[MAX_LIST]; int ndisks = 0;
    const char *ports[MAX_LIST + 1]; int nports = 0;
    int opt;
    while ((opt = getopt(argc, argv, "k:f:i:c:Kr:x:nd:m:p:P:S:l:sD:v:g:")) != -1) {
        switch (opt) {
        case 'k': kernel = optarg; break;
        case 'f': format = atoi(optarg); break;
        case 'i': initramfs = optarg; break;
        case 'c': cmdline = optarg; break;
        case 'K': kaslr_seed = 1; break;
        case 'r': root = optarg; break;
        case 'x': exec_path = optarg; break;
        case 'n': no_init = 1; break;
        case 'd': if (ndisks < MAX_LIST) disks[ndisks++] = optarg; break;
        case 'm': mem = atoi(optarg); break;
        case 'p': cpus = atoi(optarg); break;
        case 'P': if (nports < MAX_LIST) ports[nports++] = optarg; break;
        case 'S': net_stream = optarg; break;
        case 'l': logfile = optarg; break;
        case 's': serial = 1; break;
        case 'D': return dump_krunfw(optarg);
        case 'v': loglevel = atoi(optarg); break;
        case 'g': gpu_shm_mib = atol(optarg); break;
        default: fprintf(stderr, "run-libkrun: see the comment at the top of run-libkrun.c\n"); return 2;
        }
    }
    ports[nports] = NULL;
    if (!kernel && !root) { fprintf(stderr, "run-libkrun: need -k KERNEL or -r DIR\n"); return 2; }
    if (cpus < 1 || cpus > 255 || mem < 128) { fprintf(stderr, "run-libkrun: bad -m or -p\n"); return 2; }
    if (kaslr_seed && !kernel) { fprintf(stderr, "run-libkrun: -K needs -k\n"); return 2; }
    if (gpu_shm_mib < 0 || gpu_shm_mib > 65536) { fprintf(stderr, "run-libkrun: bad -g\n"); return 2; }

    check(krun_set_log_level((uint32_t)loglevel), "krun_set_log_level");
    int32_t ctx = krun_create_ctx();
    check(ctx, "krun_create_ctx");
    check(krun_set_vm_config((uint32_t)ctx, (uint8_t)cpus, (uint32_t)mem), "krun_set_vm_config");

    if (root) {
        if (no_init) check(krun_disable_implicit_init((uint32_t)ctx), "krun_disable_implicit_init");
        check(krun_set_root((uint32_t)ctx, root), "krun_set_root");
    }
    if (kernel) {
        char *full = NULL;
        size_t full_len = 0;
        if (kaslr_seed) {
            /* A seed of 0 means "no seed" to the kernel: draw again. */
            uint64_t seed = 0;
            while (seed == 0) arc4random_buf(&seed, sizeof seed);
            full_len = (cmdline ? strlen(cmdline) : 0) + sizeof " airt.kaslr_seed=" + 16;
            full = malloc(full_len);
            if (!full) { fprintf(stderr, "run-libkrun: out of memory\n"); return 2; }
            snprintf(full, full_len, "%s%sairt.kaslr_seed=%016llx", cmdline ? cmdline : "",
                     cmdline && *cmdline ? " " : "", (unsigned long long)seed);
            seed = 0;
            cmdline = full;
        }
        check(krun_set_kernel((uint32_t)ctx, kernel, (uint32_t)format, initramfs, cmdline), "krun_set_kernel");
        if (full) {
            /* libkrun has its own copy now. */
            memset_s(full, full_len, 0, full_len);
            free(full);
            cmdline = NULL;
        }
    }
    if (exec_path) {
        const char *const args[] = { NULL };
        const char *const env[] = { "PATH=/usr/bin:/bin:/sbin", NULL };
        check(krun_set_exec((uint32_t)ctx, exec_path, args, env), "krun_set_exec");
    }

    for (int i = 0; i < ndisks; i++) {
        char *spec = strdup(disks[i]);
        char *id = spec, *path = strchr(spec, ':');
        if (!path) { fprintf(stderr, "run-libkrun: -d wants ID:PATH:ro|rw\n"); return 2; }
        *path++ = 0;
        char *mode = strrchr(path, ':');
        if (!mode || (strcmp(mode, ":ro") && strcmp(mode, ":rw"))) {
            fprintf(stderr, "run-libkrun: -d wants ID:PATH:ro|rw\n"); return 2;
        }
        *mode++ = 0;
        check(krun_add_disk((uint32_t)ctx, id, path, strcmp(mode, "ro") == 0), "krun_add_disk");
    }

    if (net_stream) {
        uint8_t mac[6] = { 0x52, 0x54, 0x00, 0x12, 0x34, 0x56 };
        /* No offloads: the frames must carry finished checksums, since a plain
         * stream peer (QEMU's user network) does not complete them. */
        check(krun_add_net_unixstream((uint32_t)ctx, net_stream, -1, mac, 0, 0),
              "krun_add_net_unixstream");
    } else {
        /* TSI: only the ports asked for (an empty list exposes none; NULL would expose all). */
        check(krun_set_port_map((uint32_t)ctx, ports), "krun_set_port_map");
    }

    if (gpu_shm_mib > 0) {
        if (krun_has_feature(KRUN_FEATURE_GPU) != 1) {
            fprintf(stderr, "run-libkrun: this libkrun was built without GPU support\n"); return 2;
        }
        check(krun_set_gpu_options2((uint32_t)ctx, VIRGLRENDERER_VENUS | VIRGLRENDERER_NO_VIRGL,
                                    (uint64_t)gpu_shm_mib << 20), "krun_set_gpu_options2");
    }

    if (serial) {
        int in = 0, out = 1;
        if (logfile) {
            /* No input: an empty pipe whose write end stays open (libkrun
             * polls the input with kqueue, which refuses /dev/null). */
            int p[2];
            if (pipe(p) < 0) { perror("pipe"); return 2; }
            in = p[0];
            out = open(logfile, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (out < 0) { perror(logfile); return 2; }
        }
        check(krun_disable_implicit_console((uint32_t)ctx), "krun_disable_implicit_console");
        check(krun_add_serial_console_default((uint32_t)ctx, in, out), "krun_add_serial_console_default");
    } else if (logfile) {
        check(krun_set_console_output((uint32_t)ctx, logfile), "krun_set_console_output");
    }

    int32_t rc = krun_start_enter((uint32_t)ctx);
    die("krun_start_enter", rc);
    return 2;
}
