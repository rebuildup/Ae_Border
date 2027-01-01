/* String_Utils.h — minimal harness stub (ref/ae_stub). */
#pragma once

#include <stdio.h>

char* GetStringPtr(int strNum);
#define STR(x) GetStringPtr(x)
/* The SDK's PF_SPRINTF is plain sprintf over the host-provided buffer. */
#define PF_SPRINTF sprintf
