ARCH ?= x86_64
OUT  ?= build-out
BM_CI ?= 0

CLANG     ?= clang
LLD_LINK  ?= lld-link
READOBJ   ?= llvm-readobj

ifeq ($(strip $(OUT)),)
$(error OUT must not be empty)
endif
ifneq ($(words $(OUT)),1)
$(error OUT path must not contain whitespace: '$(OUT)')
endif
ifneq ($(OUT),$(strip $(OUT)))
$(error OUT path must not contain leading or trailing whitespace: '$(OUT)')
endif

ifeq ($(BM_CI),1)
CI_DEFS := -DBM_CI=1
MODE_TAG := ci
else ifeq ($(BM_CI),0)
CI_DEFS :=
MODE_TAG := prod
else
$(error BM_CI must be 0 or 1, got '$(BM_CI)')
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

OBJ_DIR := $(OUT)/obj-$(MODE_TAG)
OBJS := $(patsubst %,$(OBJ_DIR)/%.obj,$(subst /,_,$(SRCS)))
DEPS := $(patsubst %,$(OBJ_DIR)/%.d,$(subst /,_,$(filter-out %.S,$(SRCS))))
TARGET := $(OUT)/BOOTX64.EFI
MODE_STAMP := $(OUT)/.last_mode

LAST_MODE := $(strip $(if $(wildcard $(MODE_STAMP)),$(file < $(MODE_STAMP)),))
ifneq ($(LAST_MODE),$(MODE_TAG))
FORCE_RELINK := force_mode_relink
else
FORCE_RELINK :=
endif

.PHONY: all clean inspect force_mode_relink

all: $(TARGET)

$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

define COMPILE_RULE_C
$(OBJ_DIR)/$(subst /,_,$(1)).obj: $(1) | $(OBJ_DIR)
	$(CLANG) $(CCFLAGS) $(2) -MMD -MP -MF $(OBJ_DIR)/$(subst /,_,$(1)).d -c $$< -o $$@
endef

define COMPILE_RULE_S
$(OBJ_DIR)/$(subst /,_,$(1)).obj: $(1) | $(OBJ_DIR)
	$(CLANG) $(CCFLAGS) $(2) -c $$< -o $$@
endef

$(foreach s,$(filter %.S,$(SRCS)),$(eval $(call COMPILE_RULE_S,$(s),)))
$(foreach s,$(filter %/avx2.c,$(SRCS)),$(eval $(call COMPILE_RULE_C,$(s),-std=c17 -mavx2 -mfma)))
$(foreach s,$(filter-out %.S %/avx2.c,$(SRCS)),$(eval $(call COMPILE_RULE_C,$(s),-std=c17 -ffp-contract=off -mno-avx)))

-include $(DEPS)

$(TARGET): $(OBJS) $(FORCE_RELINK)
	$(LLD_LINK) /machine:x64 /subsystem:efi_application /entry:efi_main /nodefaultlib \
		/fixed:no /dynamicbase /nxcompat /opt:ref /out:$@ $(OBJS)
	$(file >$(MODE_STAMP),$(MODE_TAG))

inspect: $(TARGET)
	$(READOBJ) --file-headers --sections --coff-imports --coff-basereloc $(TARGET)

clean:
	rm -rf $(OUT)/obj-prod $(OUT)/obj-ci $(OUT)/obj $(MODE_STAMP) $(TARGET)
