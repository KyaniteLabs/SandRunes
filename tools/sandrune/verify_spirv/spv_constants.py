"""Verified SPIR-V binary constants, opcodes, GLSL.std.450 IDs, and enums."""
from __future__ import annotations

from enum import IntEnum

SPIRV_MAGIC = 0x07230203

Op = IntEnum("Op", {
    "Nop": 0, "SourceContinued": 2, "Source": 3, "SourceExtension": 4, "Name": 5, "MemberName": 6,
    "String": 7, "Line": 8, "Extension": 10, "ExtInstImport": 11, "ExtInst": 12, "MemoryModel": 14,
    "EntryPoint": 15, "ExecutionMode": 16, "Capability": 17, "TypeVoid": 19, "TypeBool": 20,
    "TypeInt": 21, "TypeFloat": 22, "TypeVector": 23, "TypeMatrix": 24, "TypeImage": 25,
    "TypeSampler": 26, "TypeSampledImage": 27, "TypeArray": 28, "TypeRuntimeArray": 29,
    "TypeStruct": 30, "TypeOpaque": 31, "TypePointer": 32, "TypeFunction": 33, "TypeForwardPointer": 39,
    "ConstantTrue": 41, "ConstantFalse": 42, "Constant": 43, "ConstantComposite": 44, "ConstantNull": 46,
    "SpecConstantTrue": 48, "SpecConstantFalse": 49, "SpecConstant": 50, "SpecConstantComposite": 51,
    "SpecConstantOp": 52, "Function": 54, "FunctionParameter": 55, "FunctionEnd": 56, "FunctionCall": 57,
    "Variable": 59, "Load": 61, "Store": 62, "CopyMemory": 63, "AccessChain": 65, "InBoundsAccessChain": 66,
    "Decorate": 71, "MemberDecorate": 72, "DecorationGroup": 73, "GroupDecorate": 74, "GroupMemberDecorate": 75,
    "VectorExtractDynamic": 77, "VectorInsertDynamic": 78, "VectorShuffle": 79, "CompositeConstruct": 80,
    "CompositeExtract": 81, "CompositeInsert": 82, "CopyObject": 83, "Transpose": 84,
    "ConvertFToU": 109, "ConvertFToS": 110, "ConvertSToF": 111, "ConvertUToF": 112, "UConvert": 113,
    "SConvert": 114, "FConvert": 115, "Bitcast": 124, "SNegate": 126, "FNegate": 127, "IAdd": 128,
    "FAdd": 129, "ISub": 130, "FSub": 131, "IMul": 132, "FMul": 133, "UDiv": 134, "SDiv": 135,
    "FDiv": 136, "UMod": 137, "SRem": 138, "SMod": 139, "VectorTimesScalar": 142, "MatrixTimesScalar": 143,
    "Dot": 148, "IAddCarry": 149, "ISubBorrow": 150, "UMulExtended": 151, "SMulExtended": 152,
    "Any": 154, "All": 155, "IsNan": 156, "IsInf": 157, "LogicalEqual": 164, "LogicalNotEqual": 165,
    "LogicalOr": 166, "LogicalAnd": 167, "LogicalNot": 168, "Select": 169, "IEqual": 170, "INotEqual": 171,
    "UGreaterThan": 172, "SGreaterThan": 173, "UGreaterThanEqual": 174, "SGreaterThanEqual": 175,
    "ULessThan": 176, "SLessThan": 177, "ULessThanEqual": 178, "SLessThanEqual": 179,
    "FOrdEqual": 180, "FUnordEqual": 181, "FOrdNotEqual": 182, "FUnordNotEqual": 183,
    "FOrdLessThan": 184, "FUnordLessThan": 185, "FOrdGreaterThan": 186, "FUnordGreaterThan": 187,
    "FOrdLessThanEqual": 188, "FUnordLessThanEqual": 189, "FOrdGreaterThanEqual": 190,
    "FUnordGreaterThanEqual": 191, "ShiftRightLogical": 194, "ShiftRightArithmetic": 195,
    "ShiftLeftLogical": 196, "BitwiseOr": 197, "BitwiseXor": 198, "BitwiseAnd": 199, "Not": 200,
    "BitFieldInsert": 201, "BitFieldSExtract": 202, "BitFieldUExtract": 203, "BitReverse": 204,
    "BitCount": 205, "ControlBarrier": 224, "MemoryBarrier": 225, "Phi": 245, "LoopMerge": 246,
    "SelectionMerge": 247, "Label": 248, "Branch": 249, "BranchConditional": 250, "Switch": 251,
    "Kill": 252, "Return": 253, "ReturnValue": 254, "Unreachable": 255, "NoLine": 317,
    "ModuleProcessed": 330, "ExecutionModeId": 331, "DecorateId": 332,
    "GroupNonUniformElect": 333, "GroupNonUniformAll": 334, "GroupNonUniformAny": 335,
    "GroupNonUniformAllEqual": 336, "GroupNonUniformBroadcast": 337, "GroupNonUniformBroadcastFirst": 338,
    "GroupNonUniformBallot": 339, "GroupNonUniformInverseBallot": 340, "GroupNonUniformBallotBitExtract": 341,
    "GroupNonUniformBallotBitCount": 342, "GroupNonUniformBallotFindLSB": 343, "GroupNonUniformBallotFindMSB": 344,
    "GroupNonUniformShuffle": 345, "GroupNonUniformShuffleXor": 346, "GroupNonUniformShuffleUp": 347,
    "GroupNonUniformShuffleDown": 348, "GroupNonUniformIAdd": 349, "GroupNonUniformFAdd": 350,
    "GroupNonUniformIMul": 351, "GroupNonUniformFMul": 352, "GroupNonUniformSMin": 353,
    "GroupNonUniformUMin": 354, "GroupNonUniformFMin": 355, "GroupNonUniformSMax": 356,
    "GroupNonUniformUMax": 357, "GroupNonUniformFMax": 358,
    "TypeCooperativeMatrixKHR": 4456, "CooperativeMatrixLoadKHR": 4457, "CooperativeMatrixStoreKHR": 4458,
    "CooperativeMatrixMulAddKHR": 4459, "CooperativeMatrixLengthKHR": 4460,
    "SDot": 4450, "UDot": 4451, "SUDot": 4452,
})
GLSLstd450 = IntEnum("GLSLstd450", {
    "Round": 1, "RoundEven": 2, "Trunc": 3, "FAbs": 4, "SAbs": 5, "FSign": 6, "SSign": 7,
    "Floor": 8, "Ceil": 9, "Fract": 10, "FMin": 37, "UMin": 38, "SMin": 39, "FMax": 40,
    "UMax": 41, "SMax": 42, "FClamp": 43, "UClamp": 44, "SClamp": 45, "Fma": 50,
    "PackSnorm4x8": 54, "PackUnorm4x8": 55, "PackSnorm2x16": 56, "PackUnorm2x16": 57,
    "PackHalf2x16": 58, "UnpackSnorm2x16": 59, "UnpackUnorm2x16": 60, "UnpackHalf2x16": 62,
    "UnpackSnorm4x8": 63, "UnpackUnorm4x8": 64,
})
StorageClass = IntEnum("StorageClass", {
    "UniformConstant": 0, "Input": 1, "Uniform": 2, "Output": 3, "Workgroup": 4, "CrossWorkgroup": 5,
    "Private": 6, "Function": 7, "Generic": 8, "PushConstant": 9, "AtomicCounter": 10, "Image": 11, "StorageBuffer": 12,
})
Decoration = IntEnum("Decoration", {
    "RelaxedPrecision": 0, "SpecId": 1, "Block": 2, "BufferBlock": 3, "RowMajor": 4, "ColMajor": 5,
    "ArrayStride": 6, "MatrixStride": 7, "BuiltIn": 11, "NoPerspective": 13, "Flat": 14,
    "NonWritable": 24, "NonReadable": 25, "Binding": 33, "DescriptorSet": 34, "Offset": 35,
})
BuiltIn = IntEnum("BuiltIn", {
    "NumWorkgroups": 24, "WorkgroupSize": 25, "WorkgroupId": 26, "LocalInvocationId": 27,
    "GlobalInvocationId": 28, "LocalInvocationIndex": 29, "SubgroupSize": 36, "SubgroupMaxSize": 37,
    "NumSubgroups": 38, "NumEnqueuedSubgroups": 39, "SubgroupId": 40, "SubgroupLocalInvocationId": 41,
})
CooperativeMatrixLayout = IntEnum("CooperativeMatrixLayout", {"RowMajorKHR": 0, "ColumnMajorKHR": 1})
CooperativeMatrixUse = IntEnum("CooperativeMatrixUse", {"MatrixAKHR": 0, "MatrixBKHR": 1, "MatrixAccumulatorKHR": 2})

OP_NAMES: dict[int, str] = {m.value: f"Op{m.name}" for m in Op}
GLSL_STD_450_NAMES: dict[int, str] = {m.value: m.name for m in GLSLstd450}
STORAGE_CLASS_NAMES: dict[int, str] = {m.value: m.name for m in StorageClass}
BUILTIN_NAMES: dict[int, str] = {m.value: m.name for m in BuiltIn}

OPS_WITH_RESULT_ONLY = frozenset({
    Op.ExtInstImport, Op.Label, Op.TypeVoid, Op.TypeBool, Op.TypeInt, Op.TypeFloat, Op.TypeVector,
    Op.TypeMatrix, Op.TypeImage, Op.TypeSampler, Op.TypeSampledImage, Op.TypeArray, Op.TypeRuntimeArray,
    Op.TypeStruct, Op.TypeOpaque, Op.TypePointer, Op.TypeFunction, Op.TypeCooperativeMatrixKHR,
})
BRANCH_TERMINATORS = frozenset({Op.Branch, Op.BranchConditional, Op.Switch, Op.Return, Op.ReturnValue, Op.Unreachable, Op.Kill})
_NO_RESULT_OPS = frozenset({
    Op.Nop, Op.SourceContinued, Op.Source, Op.SourceExtension, Op.Name, Op.MemberName, Op.String, Op.Line,
    Op.Extension, Op.MemoryModel, Op.EntryPoint, Op.ExecutionMode, Op.Capability, Op.TypeForwardPointer,
    Op.FunctionEnd, Op.Store, Op.CopyMemory, Op.Decorate, Op.MemberDecorate, Op.DecorationGroup,
    Op.GroupDecorate, Op.GroupMemberDecorate, Op.ControlBarrier, Op.MemoryBarrier, Op.LoopMerge,
    Op.SelectionMerge, Op.NoLine, Op.ModuleProcessed, Op.ExecutionModeId, Op.DecorateId, Op.CooperativeMatrixStoreKHR,
})
OPS_WITH_TYPE_AND_RESULT = frozenset((set(Op) - OPS_WITH_RESULT_ONLY - BRANCH_TERMINATORS - _NO_RESULT_OPS) | {-1})
