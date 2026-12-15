.section .text,"xr"
.align 4
.global bm_arm64_ap_trampoline
.global bm_psci_cpu_on_hvc
.global bm_psci_cpu_on_smc
.extern bm_arm64_ap_main
.extern bm_arm64_vectors

/*
 * PSCI_CPU_ON (0xC4000003) hardcoded conduits.
 * Function ID is fixed in assembly so production binaries cannot repurpose
 * these stubs for PSCI_SYSTEM_OFF (0x84000008) or debug exit.
 */
bm_psci_cpu_on_hvc:
    mov x3, x2
    mov x2, x1
    mov x1, x0
    movz x0, #0x0003
    movk x0, #0xc400, lsl #16
    hvc #0
    ret

bm_psci_cpu_on_smc:
    mov x3, x2
    mov x2, x1
    mov x1, x0
    movz x0, #0x0003
    movk x0, #0xc400, lsl #16
    smc #0
    ret

/*
 * PSCI CPU_ON secondary core entry point (MMU off, caches off, DAIF masked).
 * x0 = physical pointer to struct bm_arm64_ap_launch:
 *   offset  0: ttbr0
 *   offset  8: tcr
 *   offset 16: mair
 *   offset 24: sctlr
 *   offset 32: stack_top
 *   offset 40: hcr_el2
 */
bm_arm64_ap_trampoline:
    msr daifset, #0xf
    msr spsel, #1
    mov x19, x0

    mrs x1, CurrentEL
    lsr x1, x1, #2

    adrp x2, bm_arm64_vectors
    add x2, x2, :lo12:bm_arm64_vectors

    ldr x3, [x19, #0]
    ldr x4, [x19, #8]
    ldr x5, [x19, #16]
    ldr x6, [x19, #24]
    ldr x7, [x19, #32]

    cmp x1, #2
    b.eq 1f

    /* EL1 bring-up */
    mrs x8, cpacr_el1
    orr x8, x8, #(3 << 20)
    msr cpacr_el1, x8
    msr vbar_el1, x2
    msr mair_el1, x5
    msr tcr_el1, x4
    msr ttbr0_el1, x3
    isb
    tlbi vmalle1
    ic iallu
    dsb nsh
    isb
    msr sctlr_el1, x6
    isb
    b 4f

1:
    /* EL2 bring-up: match BSP HCR_EL2.E2H before programming CPTR/TCR/SCTLR */
    ldr x9, [x19, #40]
    mrs x8, hcr_el2
    mov x10, #1
    lsl x10, x10, #34
    and x9, x9, x10
    bic x8, x8, x10
    orr x8, x8, x9
    msr hcr_el2, x8
    isb

    mrs x8, cptr_el2
    cbnz x9, 2f
    bic x8, x8, #(1 << 10)
    b 3f
2:
    orr x8, x8, #(3 << 20)
3:
    msr cptr_el2, x8
    msr vbar_el2, x2
    msr mair_el2, x5
    msr tcr_el2, x4
    msr ttbr0_el2, x3
    isb
    tlbi alle2
    ic iallu
    dsb nsh
    isb
    msr sctlr_el2, x6
    isb

4:
    and x7, x7, #-16
    mov sp, x7

    mov x0, x19
    bl bm_arm64_ap_main

5:
    msr daifset, #0xf
    wfi
    b 5b
