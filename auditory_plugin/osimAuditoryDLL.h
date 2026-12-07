#ifndef _osimAuditoryDLL_h_
#define _osimAuditoryDLL_h_

#ifndef _WIN32
    #define OSIMAUDITORY_API
#else
    #ifdef OSIMAUDITORY_EXPORTS
        #define OSIMAUDITORY_API __declspec(dllexport)
    #else
        #define OSIMAUDITORY_API __declspec(dllimport)
    #endif
#endif

#endif // _osimAuditoryDLL_h_
