include "../../../../include/lldb/Core/PropertiesBase.td"

let Definition = "processgdbremote" in {
  def PacketTimeout: Property<"packet-timeout", "UInt64">,
    Global,
#ifdef LLDB_SANITIZED
    DefaultUnsignedValue<60>,
#else
    DefaultUnsignedValue<5>,
#endif
    Desc<"Specify the default packet timeout in seconds.">;
  def ResumeTimeout : Property<"resume-timeout", "UInt64">,
                      Global,
                      DefaultUnsignedValue<5>,
                      Desc<"Seconds to wait for the asynchronous thread to "
                           "report sending the resume packet. A timeout fails "
                           "this process's resume. During a group resume, LLDB "
                           "skips remaining members and requests interrupts "
                           "for those already running.">;
  def TargetDefinitionFile: Property<"target-definition-file", "FileSpec">,
    Global,
    DefaultStringValue<"">,
    Desc<"The file that provides the description for remote target registers.">;
  def UseSVR4: Property<"use-libraries-svr4", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"If true, the libraries-svr4 feature will be used to get a hold of the process's loaded modules. This setting is only effective if lldb was build with xml support.">;
  def UseGPacketForReading: Property<"use-g-packet-for-reading", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"Specify if the server should use 'g' packets to read registers.">;
}
