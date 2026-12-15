.section .text,"xr"
.extern bm_trap
.global bm_isr_table

.macro ISR_NOERR vec
.align 16
bm_isr_\vec:
    pushq $0
    pushq $\vec
    jmp bm_isr_common
.endm

.macro ISR_ERR vec
.align 16
bm_isr_\vec:
    pushq $\vec
    jmp bm_isr_common
.endm

ISR_NOERR 0
ISR_NOERR 1
ISR_NOERR 2
ISR_NOERR 3
ISR_NOERR 4
ISR_NOERR 5
ISR_NOERR 6
ISR_NOERR 7
ISR_ERR   8
ISR_NOERR 9
ISR_ERR   10
ISR_ERR   11
ISR_ERR   12
ISR_ERR   13
ISR_ERR   14
ISR_NOERR 15
ISR_NOERR 16
ISR_ERR   17
ISR_NOERR 18
ISR_NOERR 19
ISR_NOERR 20
ISR_ERR   21
ISR_NOERR 22
ISR_NOERR 23
ISR_NOERR 24
ISR_NOERR 25
ISR_NOERR 26
ISR_NOERR 27
ISR_NOERR 28
ISR_ERR   29
ISR_ERR   30
ISR_NOERR 31

bm_isr_common:
    pushq %r15
    pushq %r14
    pushq %r13
    pushq %r12
    pushq %r11
    pushq %r10
    pushq %r9
    pushq %r8
    pushq %rbp
    pushq %rdi
    pushq %rsi
    pushq %rdx
    pushq %rcx
    pushq %rbx
    pushq %rax

    movq %rsp, %rcx
    andq $-16, %rsp
    subq $32, %rsp
    call bm_trap

.Ltrap_halt:
    cli
    hlt
    jmp .Ltrap_halt

.section .rdata,"dr"
.align 8
bm_isr_table:
    .quad bm_isr_0,  bm_isr_1,  bm_isr_2,  bm_isr_3
    .quad bm_isr_4,  bm_isr_5,  bm_isr_6,  bm_isr_7
    .quad bm_isr_8,  bm_isr_9,  bm_isr_10, bm_isr_11
    .quad bm_isr_12, bm_isr_13, bm_isr_14, bm_isr_15
    .quad bm_isr_16, bm_isr_17, bm_isr_18, bm_isr_19
    .quad bm_isr_20, bm_isr_21, bm_isr_22, bm_isr_23
    .quad bm_isr_24, bm_isr_25, bm_isr_26, bm_isr_27
    .quad bm_isr_28, bm_isr_29, bm_isr_30, bm_isr_31
