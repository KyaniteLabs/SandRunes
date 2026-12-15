.section .text,"xr"
.global bm_enter
.extern bm_main

/* void bm_enter(struct bm_boot * b) -- Win64 ABI: b in %rcx */
bm_enter:
    cli
    cld
    movq %rcx, %r12

    /* Switch to private owned stack (already mapped in both old & new CR3) */
    movq 160(%r12), %rsp

    /* Set CR0.WP (bit 16) */
    movq %cr0, %rax
    orq $0x10000, %rax
    movq %rax, %cr0

    /* Set IA32_EFER.NXE (bit 11) */
    movl $0xC0000080, %ecx
    rdmsr
    orl $0x800, %eax
    wrmsr

    /* Load private CR3 */
    movq 200(%r12), %rax
    movq %rax, %cr3

    /* Load owned GDT, TSS, and IDT */
    movq 192(%r12), %r13
    lgdt 64(%r13)

    /* Reload CS to 0x08 */
    pushq $0x08
    leaq .Lreload_cs(%rip), %rax
    pushq %rax
    lretq

.Lreload_cs:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    xorl %eax, %eax
    movw %ax, %fs
    movw %ax, %gs

    movw $0x18, %ax
    ltr %ax
    lidt 80(%r13)

    /* 16-byte align RSP + 32-byte Win64 shadow space */
    andq $-16, %rsp
    subq $32, %rsp
    movq %r12, %rcx
    call bm_main

.Lhalt:
    cli
    hlt
    jmp .Lhalt

.global bm_ap_load_sys_tables
/* void bm_ap_load_sys_tables(uint64_t tbl_phys) -- Win64 ABI: tbl_phys in %rcx */
bm_ap_load_sys_tables:
    lgdt 64(%rcx)
    pushq $0x08
    leaq .Lap_reload_cs(%rip), %rax
    pushq %rax
    lretq

.Lap_reload_cs:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    xorl %eax, %eax
    movw %ax, %fs
    movw %ax, %gs
    movw $0x18, %ax
    ltr %ax
    lidt 80(%rcx)
    ret
