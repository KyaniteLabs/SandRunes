ARCH ?= x86_64
OUT  ?= build-out
BM_CI ?= 0
BM_TARGET ?= generic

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

ifeq ($(BM_TARGET),generic)
TARGET_DEFS :=
TARGET_TAG := generic
else ifeq ($(BM_TARGET),steamdeck)
ifneq ($(ARCH),x86_64)
$(error BM_TARGET=steamdeck requires ARCH=x86_64, got '$(ARCH)')
endif
TARGET_DEFS := -DBM_TARGET_STEAMDECK=1
TARGET_TAG := steamdeck
else
$(error BM_TARGET must be generic or steamdeck, got '$(BM_TARGET)')
endif

BUILD_TAG := $(MODE_TAG)-$(TARGET_TAG)

CORE_SRCS := \
	efi/entry.c \
	efi/files.c \
	efi/gop.c \
	core/main.c \
	core/mem.c \
	core/math.c \
	core/sha256.c \
	core/gguf.c \
	core/llama.c \
	core/quant.c \
	core/console.c \
	gpu/gpu.c \
	gpu/amd_rdna2_pm4.c \
	gpu/amd_rdna2_psp.c

ifeq ($(ARCH),x86_64)
TARGET_TRIPLE := x86_64-unknown-windows-msvc
LLD_MACHINE := x64
EFI_NAME := BOOTX64.EFI
ARCH_CCFLAGS := -mno-red-zone
BASE_CFLAGS := -std=c17 -ffp-contract=off -mno-avx
SIMD_SRCS := kernels/x86_64/avx2.c
SIMD_CFLAGS := -std=c17 -mavx2 -mfma -mf16c
ARCH_SRCS := \
	arch/x86_64/entry.S \
	arch/x86_64/exceptions.S \
	arch/x86_64/trampoline.S \
	arch/x86_64/paging.c \
	arch/x86_64/acpi.c \
	arch/x86_64/pci.c \
	arch/x86_64/smp.c \
	arch/x86_64/cpu.c \
	arch/x86_64/uart.c \
	$(SIMD_SRCS)
else ifeq ($(ARCH),aarch64)
TARGET_TRIPLE := aarch64-unknown-windows-msvc
LLD_MACHINE := arm64
EFI_NAME := BOOTAA64.EFI
ARCH_CCFLAGS :=
BASE_CFLAGS := -std=c17 -ffp-contract=off
SIMD_SRCS := arch/aarch64/simd_neon.c
SIMD_CFLAGS := -std=c17
ARCH_SRCS := \
	arch/aarch64/entry.S \
	arch/aarch64/vectors.S \
	arch/aarch64/smp_entry.S \
	arch/aarch64/acpi_fdt.c \
	arch/aarch64/smp.c \
	arch/aarch64/cpu.c \
	arch/aarch64/uart.c \
	$(SIMD_SRCS)
else
$(error Unsupported ARCH '$(ARCH)' (expected x86_64 or aarch64))
endif

CCFLAGS := --target=$(TARGET_TRIPLE) -ffreestanding -fno-builtin \
           -fno-stack-protector $(ARCH_CCFLAGS) -O2 \
           -Wall -Wextra -Wpedantic -Wshadow -Werror \
           -Iinclude -DBM_FREESTANDING=1 $(CI_DEFS) $(TARGET_DEFS)

SRCS := $(CORE_SRCS) $(ARCH_SRCS)
OBJ_DIR := $(OUT)/obj-$(ARCH)-$(BUILD_TAG)
OBJS := $(patsubst %,$(OBJ_DIR)/%.obj,$(subst /,_,$(SRCS)))
DEPS := $(patsubst %,$(OBJ_DIR)/%.d,$(subst /,_,$(filter-out %.S,$(SRCS))))
TARGET := $(OUT)/$(EFI_NAME)
MODE_STAMP := $(OUT)/.last_mode_$(ARCH)

LAST_MODE := $(strip $(if $(wildcard $(MODE_STAMP)),$(file < $(MODE_STAMP)),))
ifneq ($(LAST_MODE),$(BUILD_TAG))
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
$(foreach s,$(SIMD_SRCS),$(eval $(call COMPILE_RULE_C,$(s),$(SIMD_CFLAGS))))
$(foreach s,$(filter-out %.S $(SIMD_SRCS),$(SRCS)),$(eval $(call COMPILE_RULE_C,$(s),$(BASE_CFLAGS))))

-include $(DEPS)

$(TARGET): $(OBJS) $(FORCE_RELINK)
	$(LLD_LINK) /machine:$(LLD_MACHINE) /subsystem:efi_application /entry:efi_main /nodefaultlib \
		/fixed:no /dynamicbase /nxcompat /opt:ref /out:$@ $(OBJS)
	$(file >$(MODE_STAMP),$(BUILD_TAG))

inspect: $(TARGET)
	$(READOBJ) --file-headers --sections --coff-imports --coff-basereloc $(TARGET)

clean:
	rm -rf $(OUT)/obj-* $(OUT)/obj $(OUT)/.last_mode* $(OUT)/BOOTX64.EFI $(OUT)/BOOTAA64.EFI
