#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct ane_dev_info {
    int abi_major;
    uint32_t chip_family;
    int fd;
};

struct ane_nn {
    int baked;
    uint16_t inputs[2][32];
    uint16_t output[32];
};

int ane_device_info(int index, struct ane_dev_info * info);
struct ane_nn * __ane_init_on(const char * path, int fd);
void __ane_free(struct ane_nn * nn);
uint64_t __ane_src_size(struct ane_nn * nn, uint32_t idx);
uint64_t __ane_dst_size(struct ane_nn * nn, uint32_t idx);
void __ane_send(struct ane_nn * nn, void * bytes, uint32_t idx);
void __ane_read(struct ane_nn * nn, void * bytes, uint32_t idx);
int ane_exec(struct ane_nn * nn);

int ane_device_info(int index, struct ane_dev_info * info) {
    if (index != 0) {
        return -1;
    }
    *info = (struct ane_dev_info) {1, 13, open("/dev/null", O_RDONLY | O_CLOEXEC)};
    return info->fd < 0 ? -1 : 0;
}

struct ane_nn * __ane_init_on(const char * path, int fd) {
    FILE * file = fopen(path, "rb");
    if (!file) {
        return NULL;
    }
    const int baked = fgetc(file) == 'b';
    fclose(file);
    struct ane_nn * nn = fcntl(fd, F_GETFD) >= 0 ? calloc(1, sizeof(struct ane_nn)) : NULL;
    if (nn) {
        nn->baked = baked;
    }
    return nn;
}

void __ane_free(struct ane_nn * nn) { free(nn); }

uint64_t __ane_src_size(struct ane_nn * nn, uint32_t idx) {
    return nn && idx < 2 ? sizeof(nn->inputs[0]) : 0;
}

uint64_t __ane_dst_size(struct ane_nn * nn, uint32_t idx) {
    return nn && idx == 0 ? sizeof(nn->output) : 0;
}

void __ane_send(struct ane_nn * nn, void * bytes, uint32_t idx) {
    memcpy(nn->inputs[idx], bytes, sizeof(nn->inputs[idx]));
}

void __ane_read(struct ane_nn * nn, void * bytes, uint32_t idx) {
    if (idx == 0) {
        memcpy(bytes, nn->output, sizeof(nn->output));
    }
}

int ane_exec(struct ane_nn * nn) {
    // Rows [1,2,3], [4,5,6] and [1,0,0], [0,1,0]. Check pitch and zero-fill.
    static const uint16_t left[32]  = {0x3c00, 0x4000, 0x4200, 0, 0x4400, 0x4500, 0x4600};
    static const uint16_t right[32] = {0x3c00, 0, 0, 0, 0, 0, 0x3c00};
    const char * fail = getenv("GGML_ANE_TEST_EXEC_FAIL");
    static const uint16_t zero[32] = {0};
    if ((fail && strcmp(fail, "1") == 0) || memcmp(nn->inputs[0], nn->baked ? zero : left, sizeof(left)) ||
            memcmp(nn->inputs[1], right, sizeof(right))) {
        return -1;
    }
    nn->output[0] = left[0];
    nn->output[1] = left[4];
    nn->output[4] = left[1];
    nn->output[5] = left[5];
    return 0;
}
