#pragma once

#include "cross3dgs/instant/run.h"

namespace cross3dgs::instant {

struct CommandLine {
    RunOptions run;
    bool help = false;
    bool viewer = false;
    uint32_t viewer_every = 100;
    uint32_t viewer_width = 1280;
};

bool SelectInstant(int argc, char** argv);
CommandLine ParseCommandLine(int argc, char** argv, bool standalone);
int RunStandalone(int argc, char** argv);

}  // namespace cross3dgs::instant
