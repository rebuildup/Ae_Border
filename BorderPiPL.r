#include "AEConfig.h"
#include "AE_EffectVers.h"   // for PF_PLUG_IN_VERSION/PF_PLUG_IN_SUBVERS
#include "Border_Version.h"

/* Include AE_General.r for resource definitions on Mac */
#ifdef AE_OS_MAC
	#include <AE_General.r>
#endif

#if defined(__MACH__) && !defined(AE_OS_MAC)
	#define AE_OS_MAC 1
	#include <AE_General.r>
#endif
    
resource 'PiPL' (16000) {
    {    /* array properties: 12 elements */
        /* [1] */
        Kind {
            AEEffect
        },
        /* [2] */
        Name {
            "Border"
        },
        /* [3] */
        Category {
            "361do_plugins"
        },
#ifdef AE_OS_WIN
    #ifdef AE_PROC_INTELx64
        CodeWin64X86 {"EffectMain"},
    #endif
#else
    #ifdef AE_OS_MAC
        CodeMacIntel64 {"EffectMain"},
        CodeMacARM64 {"EffectMain"},
    #endif
#endif
        /* [6] */
        AE_PiPL_Version {
            2,
            0
        },
        /* [7] */
        AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
        /* [8] */
        // PF_VERSION(1, 1, 0, PF_Stage_DEVELOP, 1) expands to 0x00088001:
        // the AE SDK packs major at bit 19 (1 << 19 = 0x80000), minor at
        // bit 15 (1 << 15 = 0x8000) and the build number in the low 9 bits,
        // NOT as hex-concatenated 0x01010001. Verified against the
        // EffectVersion::bits encoding in potistudio/aexlo
        // crates/aexlo/src/pipl.rs.
        // Rez compiler cannot expand C macros, use literal value
        AE_Effect_Version { 0x00088001 } /* PF_VERSION(1, 1, 0, PF_Stage_DEVELOP, 1) */,
        /* [9] */
        AE_Effect_Info_Flags {
            0
        },
        /* [10] */
        // These literals equal:
        // PF_OutFlag_DEEP_COLOR_AWARE | PF_OutFlag_PIX_INDEPENDENT | PF_OutFlag_USE_OUTPUT_EXTENT | PF_OutFlag_I_EXPAND_BUFFER
        AE_Effect_Global_OutFlags  { 0x02000640 },
        // NOTE: PiPLTool requires a numeric literal here (no macros/expressions).
        // These literals equal:
        // PF_OutFlag2_SUPPORTS_THREADED_RENDERING | PF_OutFlag2_REVEALS_ZERO_ALPHA
        AE_Effect_Global_OutFlags_2 { 0x08000080 },
        /* [11] */
        AE_Effect_Match_Name {
            "361do Border"
        },
        /* [12] */
        AE_Reserved_Info {
            0
        },
        /* [13] */
        AE_Effect_Support_URL {
            "https://github.com/rebuildup/Ae_Border"
        }
    }
};
