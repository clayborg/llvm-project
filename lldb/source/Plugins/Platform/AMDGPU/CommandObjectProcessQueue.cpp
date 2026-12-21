//===-- CommandObjectProcessQueue.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PlatformAMDGPU.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Interpreter/CommandInterpreter.h"
#include "lldb/Interpreter/CommandObjectMultiword.h"
#include "lldb/Interpreter/CommandReturnObject.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Thread.h"
#include "lldb/Utility/StreamString.h"
#include "lldb/Utility/StructuredData.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::platform_AMDGPU;

namespace {
class CommandObjectProcessQueueList : public CommandObjectParsed {
public:
  CommandObjectProcessQueueList(CommandInterpreter &interpreter)
      : CommandObjectParsed(interpreter, "process queue list",
                            "List the queues of the current AMD GPU process.",
                            "process queue list",
                            eCommandRequiresProcess | eCommandTryTargetAPILock |
                                eCommandProcessMustBeLaunched |
                                eCommandProcessMustBePaused) {
    SetHelpLong("An asterisk marks the selected thread's queue. QID is the OS "
                "queue ID. Read and Write are AQL packet indices.");
  }

protected:
  void DoExecute(Args &args, CommandReturnObject &result) override {
    auto info = m_exe_ctx.GetProcessPtr()->GetKernelInfos();
    auto *dict = info ? info->GetAsDictionary() : nullptr;
    StructuredData::Array *queues = nullptr;
    if (!dict || !dict->GetValueForKeyAsArray("amd_queues", queues)) {
      result.AppendError("no AMD GPU queue information is available for this "
                         "process; select the AMD GPU target");
      return;
    }

    uint64_t selected_queue = 0;
    StructuredData::Dictionary *wave_queues = nullptr;
    Thread *thread = m_exe_ctx.GetThreadPtr();
    if (thread &&
        dict->GetValueForKeyAsDictionary("amd_wave_queues", wave_queues)) {
      auto wave_id = thread->GetSIMD().value_or(thread->GetID());
      wave_queues->GetValueForKeyAsInteger(std::to_string(wave_id),
                                           selected_queue);
    }

    Stream &out = result.GetOutputStream();
    if (queues->GetSize() == 0)
      out << "No GPU queues.\n";
    else
      out << "  ID   Agent  QID   Type       Read      Write     Size      "
             "Address\n";
    for (size_t i = 0; i < queues->GetSize(); ++i) {
      auto row = queues->GetItemAtIndexAsDictionary(i);
      uint64_t id;
      if (!row || !(*row)->GetValueForKeyAsInteger("id", id))
        continue;
      auto field = [&](llvm::StringRef key) {
        StreamString text;
        if (auto value = (*row)->GetValueForKey(key))
          value->GetDescription(text);
        else
          text << "-";
        return text.GetString().str();
      };
      out.Format("{0} {1,-4} {2,-6} {3,-5} {4,-10} {5,-9} {6,-9} {7,-9} {8}\n",
                 id == selected_queue ? "*" : " ", id, field("agent"),
                 field("qid"), field("type"), field("read"), field("write"),
                 field("size"), field("address"));
    }
    result.SetStatus(eReturnStatusSuccessFinishResult);
  }
};
} // namespace

void PlatformAMDGPU::DebuggerInitialize(Debugger &debugger) {
  auto &interpreter = debugger.GetCommandInterpreter();
  auto process = interpreter.GetCommandSPExact("process");
  if (!process)
    return;
  auto queue = std::make_shared<CommandObjectMultiword>(
      interpreter, "queue", "Commands for inspecting AMD GPU queues.");
  queue->LoadSubCommand(
      "list", std::make_shared<CommandObjectProcessQueueList>(interpreter));
  process->LoadSubCommand("queue", queue);
}
