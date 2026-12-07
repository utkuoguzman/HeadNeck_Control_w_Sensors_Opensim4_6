#include <OpenSim/OpenSim.h>
#include "RegisterTypes_osimAuditory.h"
#include "BinauralAuditorySensor.h"

static osimAuditoryInstantiator auditory_instantiator;

OSIMAUDITORY_API void RegisterTypes_osimAuditory()
{
    try {
        OpenSim::Object::registerType(OpenSim::BinauralAuditorySensor());
    } catch (const std::exception& e) {
        std::cerr << "Error during osimAuditory registration: " << e.what() << std::endl;
    }
}

osimAuditoryInstantiator::osimAuditoryInstantiator()
{
    registerDllClasses();
}

void osimAuditoryInstantiator::registerDllClasses()
{
    RegisterTypes_osimAuditory();
}
