/* String_Utils.h stand-in — minimal harness stub (ref/stub).
 *
 * Stands in for the SDK header of the same name (included by Border.h);
 * renamed to state its responsibility — it provides the string macros. */
#pragma once

#include <stdio.h>

char* GetStringPtr(int strNum);
#define STR(x) GetStringPtr(x)
/* The SDK's PF_SPRINTF is plain sprintf over the host-provided buffer. */
#define PF_SPRINTF sprintf
