.section .text,"xr"
.align 11
.global bm_arm64_vectors
.extern bm_trap

.macro BM_VEC_ENTRY vec_id
.align 7
    sub sp, sp, #192
    stp x0, x1, [sp, #0]
    stp x2, x3, [sp, #16]
    stp x4, x5, [sp, #32]
    stp x6, x7, [sp, #48]
    stp x8, x9, [sp, #64]
    stp x10, x11, [sp, #80]
    stp x12, x13, [sp, #96]
    stp x14, x15, [sp, #112]
    mov x0, #\vec_id
    b bm_arm64_trap_common
.endm

bm_arm64_vectors:
    BM_VEC_ENTRY 0
    BM_VEC_ENTRY 1
    BM_VEC_ENTRY 2
    BM_VEC_ENTRY 3
    BM_VEC_ENTRY 4
    BM_VEC_ENTRY 5
    BM_VEC_ENTRY 6
    BM_VEC_ENTRY 7
    BM_VEC_ENTRY 8
    BM_VEC_ENTRY 9
    BM_VEC_ENTRY 10
    BM_VEC_ENTRY 11
    BM_VEC_ENTRY 12
    BM_VEC_ENTRY 13
    BM_VEC_ENTRY 14
    BM_VEC_ENTRY 15

bm_arm64_trap_common:
    /* Populate vector (offset 120), err_code=esr (128), rip=elr (136), far (144) in bm_trap_frame */
    str x0, [sp, #120]
    mrs x3, CurrentEL
    lsr x3, x3, #2
    cmp x3, #2
    b.eq 1f
    mrs x1, esr_el1
    mrs x2, elr_el1
    mrs x4, far_el1
    b 2f
1:
    mrs x1, esr_el2
    mrs x2, elr_el2
    mrs x4, far_el2
2:
    str x1, [sp, #128]
    str x2, [sp, #136]
    str x4, [sp, #144]
    mov x0, sp
    bl bm_trap
3:
    wfi
    b 3b
