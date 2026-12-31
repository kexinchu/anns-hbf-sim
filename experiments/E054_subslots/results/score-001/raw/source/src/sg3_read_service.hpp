#pragma once
#include <istream>
// Shared generic EventLab entry. FTL supplies an already validated trace.
int detailed_read_service(int argc,char** argv,std::istream& trace);
