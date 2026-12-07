#ifndef _RegisterTypes_osimAuditory_h_
#define _RegisterTypes_osimAuditory_h_

#include "osimAuditoryDLL.h"

extern "C" {
    OSIMAUDITORY_API void RegisterTypes_osimAuditory();
}

class osimAuditoryInstantiator {
public:
    osimAuditoryInstantiator();
private:
    void registerDllClasses();
};

#endif // _RegisterTypes_osimAuditory_h_
