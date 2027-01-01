/* AEGP_SuiteHandler.h — minimal harness stub (ref/ae_stub).
 * The real header wraps suite acquisition; the old kernel only constructs the
 * handler in About() (no suite member is dereferenced), so the stub keeps a
 * bare constructor. */
#pragma once

#include "AE_EffectCB.h"

class AEGP_SuiteHandler {
public:
    AEGP_SuiteHandler(struct SPBasicSuite* pica_basicP)
        : pica_basicP_(pica_basicP)
    {
    }
    struct SPBasicSuite* pica_basicP_;
};
