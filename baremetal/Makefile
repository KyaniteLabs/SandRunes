ARCH ?= x86_64
OUT  ?= build-out
BM_CI ?= 0

CLANG     ?= clang
LLD_LINK  ?= lld-link
READOBJ   ?= llvm-readobj

ifeq ($(BM_CI),1)
CI_DEFS := -DBM_CI=1
else
CI_DEFS :=
endif

CCFLAGS := --target=x86_64-unknown-windows-msvc -ffreestanding -fno-builtin \
           -fno-stack-protector -mno-red-zone -O2 -Wall -Wextra -Werror \
           -Iinclude -DBM_FREESTANDING=1 $(CI_DEFS)

SRCS := \
	efi/entry.c \
	efi/files.c \
	efi/gop.c \
	arch/x86_64/entry.S \
	arch/x86_64/exceptions.S \
	arch/x86_64/paging.c \
	arch/x86_64/cpu.c \
	arch/x86_64/uart.c \
	core/main.c \
	core/mem.c \
	core/math.c \
	core/sha256.c \
	core/gguf.c \
	core/llama.c \
	core/quant.c \
	core/console.c \
	kernels/x86_64/avx2.c

OBJ_DIR := $(OUT)/obj
OBJS := $(patsubst %,$(OBJ_DIR)/%.obj,$(subst /,_,$(SRCS)))
TARGET := $(OUT)/BOOTX64.EFI

.PHONY: all clean inspect

all: $(TARGET)

$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

define COMPILE_RULE
$(OBJ_DIR)/$(subst /,_,$(1)).obj: $(1) | $(OBJ_DIR)
	$(CLANG) $(CCFLAGS) $(2) -c $$< -o $$@
endef

$(foreach s,$(filter %.S,$(SRCS)),$(eval $(call COMPILE_RULE,$(s),)))
$(foreach s,$(filter %/avx2.c,$(SRCS)),$(eval $(call COMPILE_RULE,$(s),-std=c17 -mavx2 -mfma)))
$(foreach s,$(filter-out %.S %/avx2.c,$(SRCS)),$(eval $(call COMPILE_RULE,$(s),-std=c17 -ffp-contract=off -mno-avx)))

$(TARGET): $(OBJS)
	$(LLD_LINK) /machine:x64 /subsystem:efi_application /entry:efi_main /nodefaultlib \
		/fixed:no /dynamicbase /nxcompat /opt:ref /out:$@ $^

inspect: $(TARGET)
	$(READOBJ) --file-headers --sections --coff-imports --coff-basereloc $(TARGET)

clean:
	rm -rf $(OBJ_DIR) $(TARGET)
