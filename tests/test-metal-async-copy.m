#import <Metal/Metal.h>

#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-metal/ggml-metal-device.h"

// Hold the physical queue independently of the backend's last submission. Before
// recording the marker the context is idle. After it, completion is impossible
// until the CPU signals the event, even on a fast GPU.
bool test_metal_async_copy(ggml_backend_t backend, struct ggml_tensor * base, struct ggml_tensor * low,
                           struct ggml_tensor * high, struct ggml_tensor * dst);

bool test_metal_async_copy(ggml_backend_t backend, struct ggml_tensor * base, struct ggml_tensor * low,
                           struct ggml_tensor * high, struct ggml_tensor * dst) {
    @autoreleasepool {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_metal_device_t metal = dev->context;
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(metal);
        id<MTLSharedEvent> gate = [queue.device newSharedEvent];
        ggml_backend_event_t marker = ggml_backend_event_new(dev);
        GGML_ASSERT(gate && marker);

        const size_t bytes = ggml_nbytes(base);
        const size_t shift = high->view_offs;
        uint8_t * input = malloc(bytes);
        uint8_t * idle = calloc(bytes, 1);
        uint8_t * before = calloc(bytes, 1);
        uint8_t * queued = calloc(bytes, 1);
        GGML_ASSERT(input && idle && before && queued);
        for (size_t i = 0; i < bytes; ++i) {
            input[i] = (uint8_t) (i % 251 + 1);
        }
        const bool shared = ggml_metal_buffer_is_shared(base->buffer->context);
        ggml_backend_synchronize(backend);
        id<MTLCommandBuffer> hold = [queue commandBuffer];
        [hold encodeWaitForEvent:gate value:1];
        [hold commit];
        // A regression to a blocking transfer must fail the test instead of hanging CI.
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC), dispatch_get_global_queue(0, 0), ^{
            if (gate.signaledValue == 0) {
                gate.signaledValue = 1;
            }
        });

        ggml_backend_tensor_set_async(backend, base, input, 0, bytes);
        ggml_backend_tensor_copy_async(backend, backend, base, dst);
        ggml_backend_tensor_get_async(backend, dst, idle, 0, bytes);
        const bool idle_ok = shared ? memcmp(idle, input, bytes) == 0 : idle[0] == 0;

        ggml_backend_event_record(marker, backend);
        ggml_backend_tensor_get_async(backend, base, before, 0, bytes);
        ggml_backend_tensor_set_async(backend, base, input + shift, 0, shift);
        ggml_backend_tensor_copy_async(backend, backend, low, high);
        ggml_backend_tensor_get_async(backend, base, queued, 0, bytes);
        const bool deferred = gate.signaledValue == 0 && before[0] == 0 && queued[0] == 0;
        gate.signaledValue = 1;
        ggml_backend_synchronize(backend);
        bool ok = idle_ok && deferred && hold.status == MTLCommandBufferStatusCompleted &&
                  memcmp(idle, input, bytes) == 0 && memcmp(before, input, bytes) == 0;
        memcpy(input, input + shift, shift);
        memmove(input + shift, input, bytes - shift);
        ok = ok && memcmp(queued, input, bytes) == 0;
        fprintf(stderr, "Metal %s queue ordering: idle=%d deferred=%d result=%s\n",
                shared ? "shared" : "private", idle_ok, deferred, ok ? "PASS" : "FAIL");
        ggml_backend_event_free(marker);
        [gate release];
        free(input);
        free(idle);
        free(before);
        free(queued);
        return ok;
    }
}
