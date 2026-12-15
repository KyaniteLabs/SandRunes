.section .text,"xr"
.align 4
.global bm_enter
.extern bm_main
.extern bm_arm64_vectors

/* _Noreturn void bm_enter(struct bm_boot * b) -- AArch64 ABI: b in x0 */
bm_enter:
    msr daifset, #0xf
    mov x19, x0

    /* Switch to private owned stack (offset 160 = offsetof(struct bm_boot, stack_top)) */
    ldr x1, [x19, #160]
    and x1, x1, #-16
    mov sp, x1

    /* Install owned exception vector table for current EL (EL1 or EL2) */
    adrp x2, bm_arm64_vectors
    add x2, x2, :lo12:bm_arm64_vectors
    mrs x3, CurrentEL
    lsr x3, x3, #2
    cmp x3, #2
    b.eq 1f
    msr vbar_el1, x2
    b 2f
1:
    msr vbar_el2, x2
2:
    isb

    mov x0, x19
    bl bm_main

3:
    wfi
    b 3b
