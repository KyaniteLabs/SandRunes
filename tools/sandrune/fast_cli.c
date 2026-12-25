/*
 * sandrunes-fast - Low-latency POSIX C11 front-door for the SandRunes CLI.
 *
 * Serves zero-arg quickstart, --help, lab help, and --version directly without
 * spawning Python (~0.3 ms vs ~91 ms). Serves TTL=60s stat-validated cached
 * read-only outputs for recipes, models, doctor, recommend, and advise
 * (with optional --json) and transparently execvp()s Python on miss or any
 * mutating/streaming command.
 */

#define _DARWIN_C_SOURCE 1
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#ifndef SANDRUNES_VERSION
#define SANDRUNES_VERSION "0.10.3"
#endif

#define FAST_CACHE_TTL_SEC 60
#define FAST_CACHE_MAX_BYTES (4u * 1024u * 1024u)

static const char * g_argv0 = NULL;

static int reject_control_chars(int argc, char ** argv) {
    for (int i = 0; i < argc; ++i) {
        const unsigned char * p = (const unsigned char *) argv[i];
        while (*p != '\0') {
            if (*p < 0x20u || *p == 0x7fu) {
                fprintf(stderr, "error: control character in argument %d\n", i);
                return -1;
            }
            ++p;
        }
    }
    return 0;
}

static const char * base_prog_name(const char * argv0) {
    if (argv0 == NULL || argv0[0] == '\0') {
        return "sandrunes";
    }
    const char * slash = strrchr(argv0, '/');
    const char * name = slash ? slash + 1 : argv0;
    if (strcmp(name, "sandrune") == 0) {
        return "sandrune";
    }
    return "sandrunes";
}

static int64_t path_mtime_ns(const char * path) {
    struct stat st;
    if (path == NULL || path[0] == '\0' || stat(path, &st) != 0) {
        return -1;
    }
#if defined(__APPLE__)
    return (int64_t) st.st_mtimespec.tv_sec * 1000000000LL + (int64_t) st.st_mtimespec.tv_nsec;
#else
    return (int64_t) st.st_mtim.tv_sec * 1000000000LL + (int64_t) st.st_mtim.tv_nsec;
#endif
}

static uint64_t fnv1a_update(uint64_t h, const void * data, size_t n) {
    const unsigned char * p = (const unsigned char *) data;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void print_quickstart(const char * prog) {
    printf(
        "SandRunes - Local AI on the silicon you already own (CLI: %s)\n\n"
        "Start in 60 seconds:\n"
        "  %s doctor               Check GPU, driver, memory, and cache health\n"
        "  %s discover             Reuse existing Ollama, LM Studio, or HF GGUFs\n"
        "  %s run qwen3:4b         Auto-sized context and GPU offload straight to chat\n"
        "  %s serve <model.gguf>   OpenAI-compatible API on 127.0.0.1:8080\n"
        "  %s ui serve --open      Open the local Web GUI (< 160 KB, zero Electron)\n\n"
        "More: '%s --help' (primary commands) or '%s lab' (all tools).\n",
        prog, prog, prog, prog, prog, prog, prog, prog);
}

static void print_help(const char * prog) {
    printf(
        "usage: %s [-h] <command> ...\n\n"
        "SandRunes - Multi-Vendor Local AI Inference Control Plane (CLI: sandrunes; alias: sandrune)\n\n"
        "positional arguments:\n"
        "  <command>\n"
        "    chat      Unified chat with automatic Fleet routing and sandboxed Code\n"
        "              Mode\n"
        "    doctor    Hardware, Vulkan/Metal/CUDA, UMA, thermal, and cache diagnostics\n"
        "    models    List local GGUF, .kloop, and .keng models with memory fit\n"
        "              verdicts\n"
        "    quantize  Quantize GGUF with imatrix calibration and fail-closed quality\n"
        "              gates\n"
        "    bench     Benchmark llama-bench throughput with optional --compare-stock\n"
        "              and ABBA gates\n"
        "    serve     Serve a GGUF model with auto-tuned llama-server (--foreground,\n"
        "              --status, --stop)\n"
        "    mesh      Mesh namespace & topology summary (peers, node, router, rpc,\n"
        "              split, fleet, pair)\n"
        "    lab       Advanced planners, profiling, receipts, and R&D tools (plan,\n"
        "              advise, prof, ...)\n"
        "    peers     Discover, add, or remove LAN/Tailnet SandRunes inference peers\n"
        "    ui        Opt-in local Web GUI (< 150 KB, zero Electron: install, serve,\n"
        "              status)\n\n"
        "options:\n"
        "  -h, --help  show this help message and exit\n\n"
        "Workflow tiers:\n"
        "  Start     : discover, pull, run, serve, chat, ui\n"
        "  Inspect   : doctor, models, recommend, advise, ceiling\n"
        "  Mesh      : node, router, peers (mesh), pair, split, rpc, fleet\n"
        "  Lab & Ops : bench, prof, quantize, optimize, prove, evolve, baremetal, waybar, preload, bootstrap\n\n"
        "Run '%s lab' or '%s <command> --help' for all advanced commands.\n",
        prog, prog, prog);
}

static void print_lab_help(const char * prog) {
    printf(
        "usage: %s lab <command> [args...]\n\n"
        "Advanced planners, profiling, receipts, and R&D commands (also callable directly):\n"
        "  Inspect   : advise, recommend, ceiling, recipes, discover, waybar\n"
        "  Lifecycle : pull, run, ps, load, unload, rm, launch\n"
        "  Agent     : code, mcp, plan\n"
        "  Lab & Ops : prof, autotune, optimize, prove, receipt, evolve, bootstrap, baremetal, preload\n\n"
        "Run '%s <command> --help' or '%s lab <command> --help'.\n",
        prog, prog, prog);
}

static int get_self_real(char * out, size_t cap) {
    char exe[PATH_MAX];
    int have_exe = 0;
#if defined(__APPLE__)
    uint32_t sz = (uint32_t) sizeof(exe);
    if (_NSGetExecutablePath(exe, &sz) == 0) {
        have_exe = 1;
    }
#else
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
        have_exe = 1;
    }
#endif
    if (!have_exe) {
        if (g_argv0 == NULL || g_argv0[0] == '\0') {
            return -1;
        }
        int wn = snprintf(exe, sizeof(exe), "%s", g_argv0);
        if (wn <= 0 || (size_t) wn >= sizeof(exe)) {
            return -1;
        }
    }
    char rp[PATH_MAX];
    const char * src = realpath(exe, rp) ? rp : exe;
    size_t len = strlen(src);
    if (len >= cap) {
        return -1;
    }
    memcpy(out, src, len + 1);
    return 0;
}

static int get_exe_dir(char * out, size_t cap) {
    char self_real[PATH_MAX];
    if (get_self_real(self_real, sizeof(self_real)) != 0) {
        return -1;
    }
    const char * slash = strrchr(self_real, '/');
    if (slash == NULL) {
        return -1;
    }
    size_t len = (size_t) (slash - self_real);
    if (len == 0) {
        len = 1;
    }
    if (len >= cap) {
        return -1;
    }
    memcpy(out, self_real, len);
    out[len] = '\0';
    return 0;
}

static int is_python_cli_script(const char * candidate, const char * self_real) {
    struct stat st;
    if (candidate == NULL || candidate[0] == '\0' || stat(candidate, &st) != 0 || !S_ISREG(st.st_mode)) {
        return 0;
    }
    char cand_real[PATH_MAX];
    if (self_real != NULL && self_real[0] != '\0' && realpath(candidate, cand_real) != NULL &&
        strcmp(cand_real, self_real) == 0) {
        return 0;
    }
    int fd = open(candidate, O_RDONLY);
    if (fd < 0) {
        return 0;
    }
    unsigned char buf[4];
    ssize_t n;
    do {
        n = read(fd, buf, sizeof(buf));
    } while (n < 0 && errno == EINTR);
    close(fd);
    /* Reject ELF/Mach-O binaries so python3 is never invoked on sandrunes-fast. */
    return n >= 2 && buf[0] == '#' && buf[1] == '!';
}

static int resolve_python_cli(char * out, size_t cap) {
    char self_real[PATH_MAX];
    if (get_self_real(self_real, sizeof(self_real)) != 0) {
        self_real[0] = '\0';
    }
    const char * env_dir = getenv("SANDRUNES_PYTHON_DIR");
    if (env_dir == NULL || env_dir[0] == '\0') {
        env_dir = getenv("SANDRUNE_PYTHON_DIR");
    }
    if (env_dir != NULL && env_dir[0] == '/') {
        int n = snprintf(out, cap, "%s/tools/sandrune/sandrune", env_dir);
        if (n > 0 && (size_t) n < cap && is_python_cli_script(out, self_real)) {
            return 0;
        }
        n = snprintf(out, cap, "%s/sandrune", env_dir);
        if (n > 0 && (size_t) n < cap && is_python_cli_script(out, self_real)) {
            return 0;
        }
    }
    char exe_dir[PATH_MAX];
    if (get_exe_dir(exe_dir, sizeof(exe_dir)) == 0) {
        static const char * const rels[] = {
            "%s/sandrune-py",
            "%s/sandrune",
            "%s/tools/sandrune/sandrune",
            "%s/../tools/sandrune/sandrune",
            "%s/../../tools/sandrune/sandrune",
            "%s/../share/sandrune/python/tools/sandrune/sandrune",
        };
        for (size_t i = 0; i < sizeof(rels) / sizeof(rels[0]); ++i) {
            int n = snprintf(out, cap, rels[i], exe_dir);
            if (n > 0 && (size_t) n < cap && is_python_cli_script(out, self_real)) {
                return 0;
            }
        }
    }
    if (is_python_cli_script("/usr/share/sandrune/python/tools/sandrune/sandrune", self_real)) {
        int n = snprintf(out, cap, "/usr/share/sandrune/python/tools/sandrune/sandrune");
        if (n > 0 && (size_t) n < cap) {
            return 0;
        }
    }
    if (is_python_cli_script("tools/sandrune/sandrune", self_real)) {
        int n = snprintf(out, cap, "tools/sandrune/sandrune");
        if (n > 0 && (size_t) n < cap) {
            return 0;
        }
    }
    return -1;
}

static int is_cacheable_cmd(int argc, char ** argv) {
    if (argc < 2 || argc > 3) {
        return 0;
    }
    if (argc == 3 && strcmp(argv[2], "--json") != 0) {
        return 0;
    }
    const char * cmd = argv[1];
    return strcmp(cmd, "recipes") == 0 ||
           strcmp(cmd, "models") == 0 ||
           strcmp(cmd, "doctor") == 0 ||
           strcmp(cmd, "recommend") == 0 ||
           strcmp(cmd, "advise") == 0;
}

static int ensure_private_dir(const char * path) {
    struct stat st;
    if (lstat(path, &st) == 0) {
        if (!S_ISDIR(st.st_mode) || st.st_uid != getuid() || (st.st_mode & 0077) != 0) {
            return -1;
        }
        return 0;
    }
    if (mkdir(path, 0700) != 0 && errno != EEXIST) {
        return -1;
    }
    if (lstat(path, &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != getuid() || (st.st_mode & 0077) != 0) {
        return -1;
    }
    return 0;
}

static int build_cache_path(
        const char * prog,
        const char * cli_path,
        int argc,
        char ** argv,
        char * out,
        size_t cap) {
    const char * xdg = getenv("XDG_CACHE_HOME");
    const char * home = getenv("HOME");
    char root[PATH_MAX];
    char dir[PATH_MAX];
    if (xdg != NULL && xdg[0] == '/') {
        int n = snprintf(root, sizeof(root), "%s/sandrune", xdg);
        if (n <= 0 || (size_t) n >= sizeof(root)) {
            return -1;
        }
    } else if (home != NULL && home[0] == '/') {
        int n = snprintf(root, sizeof(root), "%s/.cache/sandrune", home);
        if (n <= 0 || (size_t) n >= sizeof(root)) {
            return -1;
        }
    } else {
        return -1;
    }
    if (snprintf(dir, sizeof(dir), "%s/fast_cli", root) >= (int) sizeof(dir)) {
        return -1;
    }
    (void) ensure_private_dir(root);
    if (ensure_private_dir(dir) != 0) {
        return -1;
    }
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, prog, strlen(prog) + 1);
    h = fnv1a_update(h, cli_path, strlen(cli_path) + 1);
    for (int i = 1; i < argc; ++i) {
        h = fnv1a_update(h, argv[i], strlen(argv[i]) + 1);
    }
    int n = snprintf(out, cap, "%s/%016llx.cache", dir, (unsigned long long) h);
    return (n > 0 && (size_t) n < cap) ? 0 : -1;
}

static int try_serve_cache(
        const char * cache_path,
        int64_t sr_mtime,
        int64_t cfg_mtime,
        int64_t mdl_mtime,
        int * out_rc) {
    int fd = open(cache_path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) {
        return 0;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != getuid() ||
        (st.st_mode & 0077) != 0 || st.st_size <= 0 || (uint64_t) st.st_size > FAST_CACHE_MAX_BYTES) {
        close(fd);
        return 0;
    }
    size_t sz = (size_t) st.st_size;
    char * buf = (char *) malloc(sz + 1);
    if (buf == NULL) {
        close(fd);
        return 0;
    }
    size_t got = 0;
    while (got < sz) {
        ssize_t r = read(fd, buf + got, sz - got);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            close(fd);
            return 0;
        }
        if (r == 0) {
            break;
        }
        got += (size_t) r;
    }
    close(fd);
    buf[got] = '\0';
    if (got < 12 || memcmp(buf, "SRFC1\n", 6) != 0) {
        free(buf);
        return 0;
    }
    char * nl = (char *) memchr(buf + 6, '\n', got - 6);
    if (nl == NULL) {
        free(buf);
        return 0;
    }
    *nl = '\0';
    long long created = 0;
    long long c_sr = 0;
    long long c_cfg = 0;
    long long c_mdl = 0;
    int rc = 0;
    if (sscanf(buf + 6, "%lld %lld %lld %lld %d", &created, &c_sr, &c_cfg, &c_mdl, &rc) != 5) {
        free(buf);
        return 0;
    }
    time_t now = time(NULL);
    if (now < (time_t) created || (now - (time_t) created) > FAST_CACHE_TTL_SEC ||
        c_sr != (long long) sr_mtime || c_cfg != (long long) cfg_mtime || c_mdl != (long long) mdl_mtime) {
        free(buf);
        return 0;
    }
    const char * payload = nl + 1;
    size_t pay_len = got - (size_t) (payload - buf);
    size_t off = 0;
    while (off < pay_len) {
        ssize_t w = write(STDOUT_FILENO, payload + off, pay_len - off);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        off += (size_t) w;
    }
    free(buf);
    *out_rc = rc;
    return 1;
}

static void exec_python_cli(char * cli_path, int argc, char ** argv) {
    char ** py_argv = (char **) calloc((size_t) argc + 2, sizeof(char *));
    if (py_argv == NULL) {
        fprintf(stderr, "error: out of memory\n");
        _exit(127);
    }
    static char py_bin[] = "python3";
    py_argv[0] = py_bin;
    py_argv[1] = cli_path;
    for (int i = 1; i < argc; ++i) {
        py_argv[i + 1] = argv[i];
    }
    execvp("python3", py_argv);
    fprintf(stderr, "error: failed to exec python3 %s: %s\n", cli_path, strerror(errno));
    _exit(127);
}

int main(int argc, char ** argv) {
    g_argv0 = (argc > 0) ? argv[0] : NULL;
    if (reject_control_chars(argc, argv) != 0) {
        return 2;
    }
    const char * prog = base_prog_name(argc > 0 ? argv[0] : "sandrunes");

    if (argc == 1) {
        print_quickstart(prog);
        return 0;
    }
    if (argc == 2 && (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0)) {
        print_help(prog);
        return 0;
    }
    if (argc == 2 && (strcmp(argv[1], "-V") == 0 || strcmp(argv[1], "--version") == 0)) {
        printf("%s %s\n", prog, SANDRUNES_VERSION);
        return 0;
    }
    if (strcmp(argv[1], "lab") == 0 &&
        (argc == 2 || (argc == 3 && (strcmp(argv[2], "-h") == 0 || strcmp(argv[2], "--help") == 0 || strcmp(argv[2], "list") == 0)))) {
        print_lab_help(prog);
        return 0;
    }

    char cli_path[PATH_MAX];
    if (resolve_python_cli(cli_path, sizeof(cli_path)) != 0) {
        fprintf(stderr, "error: could not locate tools/sandrune/sandrune (set SANDRUNES_PYTHON_DIR)\n");
        return 1;
    }

    const char * no_cache = getenv("SANDRUNE_NO_FAST_CACHE");
    int bypass = (no_cache != NULL && no_cache[0] == '1');
    if (!bypass && is_cacheable_cmd(argc, argv)) {
        char cache_path[PATH_MAX];
        if (build_cache_path(prog, cli_path, argc, argv, cache_path, sizeof(cache_path)) == 0) {
            const char * home = getenv("HOME");
            char cfg_dir[PATH_MAX];
            char mdl_dir[PATH_MAX];
            int64_t sr_mtime = path_mtime_ns(cli_path);
            int64_t cfg_mtime = (home && home[0] == '/' &&
                snprintf(cfg_dir, sizeof(cfg_dir), "%s/.config/sandrune", home) < (int) sizeof(cfg_dir))
                ? path_mtime_ns(cfg_dir) : -1;
            int64_t mdl_mtime = (home && home[0] == '/' &&
                snprintf(mdl_dir, sizeof(mdl_dir), "%s/models", home) < (int) sizeof(mdl_dir))
                ? path_mtime_ns(mdl_dir) : -1;

            int rc = 0;
            if (try_serve_cache(cache_path, sr_mtime, cfg_mtime, mdl_mtime, &rc)) {
                return rc;
            }
            setenv("SANDRUNE_FAST_CACHE_OUT", cache_path, 1);
        }
    }

    exec_python_cli(cli_path, argc, argv);
    return 127;
}
