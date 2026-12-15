#ifndef SANDRUNE_EFI_H
#define SANDRUNE_EFI_H

#include "bm.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define EFIAPI __attribute__((ms_abi))
#else
#define EFIAPI
#endif

typedef uint64_t EFI_STATUS;
typedef void * EFI_HANDLE;
typedef uint64_t EFI_PHYSICAL_ADDRESS;
typedef uint64_t EFI_VIRTUAL_ADDRESS;
typedef uint64_t EFI_LBA;
typedef uint64_t EFI_TPL;

#define EFI_ERROR_BIT (1ull << 63)
#define EFI_ERR_CODE(x) (EFI_ERROR_BIT | (uint64_t)(x))

#define EFI_SUCCESS              0ull
#define EFI_LOAD_ERROR           EFI_ERR_CODE(1)
#define EFI_INVALID_PARAMETER    EFI_ERR_CODE(2)
#define EFI_UNSUPPORTED          EFI_ERR_CODE(3)
#define EFI_BAD_BUFFER_SIZE      EFI_ERR_CODE(4)
#define EFI_BUFFER_TOO_SMALL     EFI_ERR_CODE(5)
#define EFI_NOT_READY            EFI_ERR_CODE(6)
#define EFI_DEVICE_ERROR         EFI_ERR_CODE(7)
#define EFI_OUT_OF_RESOURCES     EFI_ERR_CODE(9)
#define EFI_NOT_FOUND            EFI_ERR_CODE(14)
#define EFI_ABORTED              EFI_ERR_CODE(21)

#define EFI_FILE_MODE_READ       0x0000000000000001ull

enum {
    EfiReservedMemoryType = 0,
    EfiLoaderCode = 1,
    EfiLoaderData = 2,
    EfiBootServicesCode = 3,
    EfiBootServicesData = 4,
    EfiRuntimeServicesCode = 5,
    EfiRuntimeServicesData = 6,
    EfiConventionalMemory = 7,
    EfiUnusableMemory = 8,
    EfiACPIReclaimMemory = 9,
    EfiACPIMemoryNVS = 10,
    EfiMemoryMappedIO = 11,
    EfiMemoryMappedIOPortSpace = 12,
    EfiPalCode = 13,
    EfiPersistentMemory = 14
};

enum {
    AllocateAnyPages = 0,
    AllocateMaxAddress = 1,
    AllocateAddress = 2
};

enum {
    PixelRedGreenBlueReserved8BitPerColor = 0,
    PixelBlueGreenRedReserved8BitPerColor = 1,
    PixelBitMask = 2,
    PixelBltOnly = 3
};

typedef struct {
    uint32_t Data1;
    uint16_t Data2;
    uint16_t Data3;
    uint8_t Data4[8];
} EFI_GUID;

typedef struct {
    uint64_t Signature;
    uint32_t Revision;
    uint32_t HeaderSize;
    uint32_t CRC32;
    uint32_t Reserved;
} EFI_TABLE_HEADER;

typedef struct {
    uint32_t Type;
    uint32_t Pad;
    EFI_PHYSICAL_ADDRESS PhysicalStart;
    EFI_VIRTUAL_ADDRESS VirtualStart;
    uint64_t NumberOfPages;
    uint64_t Attribute;
} EFI_MEMORY_DESCRIPTOR;

typedef struct {
    uint16_t Year;
    uint8_t Month;
    uint8_t Day;
    uint8_t Hour;
    uint8_t Minute;
    uint8_t Second;
    uint8_t Pad1;
    uint32_t Nanosecond;
    int16_t TimeZone;
    uint8_t Daylight;
    uint8_t Pad2;
} EFI_TIME;

typedef struct {
    uint64_t Size;
    uint64_t FileSize;
    uint64_t PhysicalSize;
    EFI_TIME CreateTime;
    EFI_TIME LastAccessTime;
    EFI_TIME ModificationTime;
    uint64_t Attribute;
    uint16_t FileName[1];
} EFI_FILE_INFO;

struct _EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL;
typedef struct _EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL {
    void * Reset;
    EFI_STATUS (EFIAPI * OutputString)(struct _EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL * This, const uint16_t * String);
    void * TestString;
    void * QueryMode;
    void * SetMode;
    void * SetAttribute;
    void * ClearScreen;
    void * SetCursorPosition;
    void * EnableCursor;
    void * Mode;
} EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL;

typedef struct {
    EFI_TABLE_HEADER Hdr;
    EFI_TPL (EFIAPI * RaiseTPL)(EFI_TPL NewTpl);
    void (EFIAPI * RestoreTPL)(EFI_TPL OldTpl);
    EFI_STATUS (EFIAPI * AllocatePages)(uint32_t Type, uint32_t MemoryType, uintptr_t Pages, EFI_PHYSICAL_ADDRESS * Memory);
    EFI_STATUS (EFIAPI * FreePages)(EFI_PHYSICAL_ADDRESS Memory, uintptr_t Pages);
    EFI_STATUS (EFIAPI * GetMemoryMap)(uintptr_t * MemoryMapSize, EFI_MEMORY_DESCRIPTOR * MemoryMap, uintptr_t * MapKey, uintptr_t * DescriptorSize, uint32_t * DescriptorVersion);
    EFI_STATUS (EFIAPI * AllocatePool)(uint32_t PoolType, uintptr_t Size, void ** Buffer);
    EFI_STATUS (EFIAPI * FreePool)(void * Buffer);
    void * CreateEvent;
    void * SetTimer;
    void * WaitForEvent;
    void * SignalEvent;
    void * CloseEvent;
    void * CheckEvent;
    void * InstallProtocolInterface;
    void * ReinstallProtocolInterface;
    void * UninstallProtocolInterface;
    EFI_STATUS (EFIAPI * HandleProtocol)(EFI_HANDLE Handle, const EFI_GUID * Protocol, void ** Interface);
    void * Reserved;
    void * RegisterProtocolNotify;
    void * LocateHandle;
    void * LocateDevicePath;
    void * InstallConfigurationTable;
    void * LoadImage;
    void * StartImage;
    void * Exit;
    void * UnloadImage;
    EFI_STATUS (EFIAPI * ExitBootServices)(EFI_HANDLE ImageHandle, uintptr_t MapKey);
    void * GetNextMonotonicCount;
    void * Stall;
    EFI_STATUS (EFIAPI * SetWatchdogTimer)(uintptr_t Timeout, uint64_t WatchdogCode, uintptr_t DataSize, const uint16_t * WatchdogData);
    void * ConnectController;
    void * DisconnectController;
    void * OpenProtocol;
    void * CloseProtocol;
    void * OpenProtocolInformation;
    void * ProtocolsPerHandle;
    void * LocateHandleBuffer;
    EFI_STATUS (EFIAPI * LocateProtocol)(const EFI_GUID * Protocol, void * Registration, void ** Interface);
} EFI_BOOT_SERVICES;

typedef struct {
    EFI_TABLE_HEADER Hdr;
    uint16_t * FirmwareVendor;
    uint32_t FirmwareRevision;
    EFI_HANDLE ConsoleInHandle;
    void * ConIn;
    EFI_HANDLE ConsoleOutHandle;
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL * ConOut;
    EFI_HANDLE StandardErrorHandle;
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL * StdErr;
    void * RuntimeServices;
    EFI_BOOT_SERVICES * BootServices;
    uintptr_t NumberOfTableEntries;
    void * ConfigurationTable;
} EFI_SYSTEM_TABLE;

typedef struct {
    uint32_t Revision;
    EFI_HANDLE ParentHandle;
    EFI_SYSTEM_TABLE * SystemTable;
    EFI_HANDLE DeviceHandle;
    void * FilePath;
    void * Reserved;
    uint32_t LoadOptionsSize;
    void * LoadOptions;
    void * ImageBase;
    uint64_t ImageSize;
    uint32_t ImageCodeType;
    uint32_t ImageDataType;
    void * Unload;
} EFI_LOADED_IMAGE_PROTOCOL;

struct _EFI_FILE_PROTOCOL;
typedef struct _EFI_FILE_PROTOCOL {
    uint64_t Revision;
    EFI_STATUS (EFIAPI * Open)(struct _EFI_FILE_PROTOCOL * This, struct _EFI_FILE_PROTOCOL ** NewHandle, const uint16_t * FileName, uint64_t OpenMode, uint64_t Attributes);
    EFI_STATUS (EFIAPI * Close)(struct _EFI_FILE_PROTOCOL * This);
    void * Delete;
    EFI_STATUS (EFIAPI * Read)(struct _EFI_FILE_PROTOCOL * This, uintptr_t * BufferSize, void * Buffer);
    void * Write;
    void * GetPosition;
    void * SetPosition;
    EFI_STATUS (EFIAPI * GetInfo)(struct _EFI_FILE_PROTOCOL * This, const EFI_GUID * InformationType, uintptr_t * BufferSize, void * Buffer);
    void * SetInfo;
    void * Flush;
} EFI_FILE_PROTOCOL;

struct _EFI_SIMPLE_FILE_SYSTEM_PROTOCOL;
typedef struct _EFI_SIMPLE_FILE_SYSTEM_PROTOCOL {
    uint64_t Revision;
    EFI_STATUS (EFIAPI * OpenVolume)(struct _EFI_SIMPLE_FILE_SYSTEM_PROTOCOL * This, EFI_FILE_PROTOCOL ** Root);
} EFI_SIMPLE_FILE_SYSTEM_PROTOCOL;

typedef struct {
    uint32_t RedMask;
    uint32_t GreenMask;
    uint32_t BlueMask;
    uint32_t ReservedMask;
} EFI_PIXEL_BITMASK;

typedef struct {
    uint32_t Version;
    uint32_t HorizontalResolution;
    uint32_t VerticalResolution;
    uint32_t PixelFormat;
    EFI_PIXEL_BITMASK PixelInformation;
    uint32_t PixelsPerScanLine;
} EFI_GRAPHICS_OUTPUT_MODE_INFORMATION;

typedef struct {
    uint32_t MaxMode;
    uint32_t Mode;
    EFI_GRAPHICS_OUTPUT_MODE_INFORMATION * Info;
    uintptr_t SizeOfInfo;
    EFI_PHYSICAL_ADDRESS FrameBufferBase;
    uintptr_t FrameBufferSize;
} EFI_GRAPHICS_OUTPUT_PROTOCOL_MODE;

struct _EFI_GRAPHICS_OUTPUT_PROTOCOL;
typedef struct _EFI_GRAPHICS_OUTPUT_PROTOCOL {
    EFI_STATUS (EFIAPI * QueryMode)(struct _EFI_GRAPHICS_OUTPUT_PROTOCOL * This, uint32_t ModeNumber, uintptr_t * SizeOfInfo, EFI_GRAPHICS_OUTPUT_MODE_INFORMATION ** Info);
    EFI_STATUS (EFIAPI * SetMode)(struct _EFI_GRAPHICS_OUTPUT_PROTOCOL * This, uint32_t ModeNumber);
    void * Blt;
    EFI_GRAPHICS_OUTPUT_PROTOCOL_MODE * Mode;
} EFI_GRAPHICS_OUTPUT_PROTOCOL;

typedef struct {
    EFI_GUID VendorGuid;
    void * VendorTable;
} EFI_CONFIGURATION_TABLE;

_Static_assert(sizeof(EFI_CONFIGURATION_TABLE) == 24, "EFI_CONFIGURATION_TABLE size");
_Static_assert(sizeof(EFI_MEMORY_DESCRIPTOR) == 40, "EFI_MEMORY_DESCRIPTOR size");
_Static_assert(offsetof(EFI_SYSTEM_TABLE, BootServices) == 96, "EFI_SYSTEM_TABLE.BootServices offset");
_Static_assert(offsetof(EFI_BOOT_SERVICES, ExitBootServices) == 232, "EFI_BOOT_SERVICES.ExitBootServices offset");

extern EFI_SYSTEM_TABLE * g_st;

EFI_STATUS bm_read_inputs(EFI_HANDLE image, struct bm_boot * b);
EFI_STATUS bm_capture_gop(struct bm_boot * b);
EFI_STATUS bm_exit_boot(EFI_HANDLE image, struct bm_boot * b);

/* Testable ExitBootServices retry driver (accepts mock BootServices) */
typedef EFI_STATUS (EFIAPI * bm_get_mem_map_fn)(
    uintptr_t * size, EFI_MEMORY_DESCRIPTOR * map, uintptr_t * key, uintptr_t * dsize, uint32_t * dver);
typedef EFI_STATUS (EFIAPI * bm_exit_boot_fn)(EFI_HANDLE image, uintptr_t key);

EFI_STATUS bm_exit_boot_with_ops(
    EFI_HANDLE image,
    struct bm_boot * b,
    uint8_t * map_buf,
    size_t map_cap,
    bm_get_mem_map_fn get_map_fn,
    bm_exit_boot_fn exit_fn,
    uint32_t max_retries);

EFI_STATUS EFIAPI efi_main(EFI_HANDLE image, EFI_SYSTEM_TABLE * st);

#ifdef __cplusplus
}
#endif

#endif
