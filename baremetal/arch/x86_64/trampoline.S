.section .rdata,"dr"
.align 16

.global bm_ap_trampoline_start
.global bm_ap_trampoline_pm32
.global bm_ap_trampoline_lm64
.global bm_ap_trampoline_end

/*
 * Relocatable AP startup trampoline copied to a 4 KiB-aligned page below 1 MiB.
 * Fixed data layout at page offset 0x200..0x25F (populated pre-CR3 switch;
 * page is then mapped RO+X under private CR3 for strict W^X):
 *   0x200: uint32_t cr3_phys
 *   0x208: uint64_t entry64_addr
 *   0x218: uint64_t handoff_ptr (points to RW-NX struct { uint64_t stack_top; uint64_t launch_ptr; })
 *   0x220: uint64_t tmp_gdt[4]  (0x00 null, 0x08 code32, 0x10 code64, 0x18 data)
 *   0x240: 6-byte GDTR          (limit=31, base=tramp_phys+0x220)
 *   0x248: 6-byte far ptr       (off=tramp_phys+pm32_off, sel=0x08)
 *   0x250: 6-byte far ptr       (off=tramp_phys+lm64_off, sel=0x10)
 */

bm_ap_trampoline_start:
.code16
    cli
    cld
    movw %cs, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss

    /* Compute 32-bit linear physical base of this trampoline page into %ebx without using stack */
    xorl %ebx, %ebx
    movw %ax, %bx
    shll $4, %ebx

    data32 lgdt 0x240

    movl %cr0, %eax
    orl $1, %eax
    movl %eax, %cr0

    data32 ljmp *0x248

.align 16
bm_ap_trampoline_pm32:
.code32
    movw $0x18, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %fs
    movw %ax, %gs
    movw %ax, %ss

    /* Enable PAE (CR4.PAE = bit 5) */
    movl %cr4, %eax
    orl $0x20, %eax
    movl %eax, %cr4

    /* Load shared 64-bit CR3 (< 4 GiB) */
    movl 0x200(%ebx), %eax
    movl %eax, %cr3

    /* Enable IA32_EFER.LME (bit 8) | IA32_EFER.NXE (bit 11) */
    movl $0xC0000080, %ecx
    rdmsr
    orl $0x900, %eax
    wrmsr

    /* Enable paging + write-protect and clear CD/NW cache-disable bits */
    movl %cr0, %eax
    andl $0x9FFFFFFF, %eax
    orl $0x80010001, %eax
    movl %eax, %cr0

    ljmp *0x250(%ebx)

.align 16
bm_ap_trampoline_lm64:
.code64
    movw $0x18, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    xorl %eax, %eax
    movw %ax, %fs
    movw %ax, %gs

    /* Zero-extend 32-bit trampoline base to 64-bit %rbx */
    movl %ebx, %ebx

    /* Read per-AP stack_top and launch_ptr from RW-NX handoff struct */
    movq 0x218(%rbx), %rsi
    movq 0(%rsi), %rsp
    movq 8(%rsi), %rcx

    /* Win64 ABI alignment (16-byte) + 32-byte shadow space */
    andq $-16, %rsp
    subq $32, %rsp

    movq 0x208(%rbx), %rax
    call *%rax

2:
    cli
    hlt
    jmp 2b

bm_ap_trampoline_end:
