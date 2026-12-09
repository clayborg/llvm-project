//===-- AddressSpec.h -------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TARGET_ADDRESSSPEC_H
#define LLDB_TARGET_ADDRESSSPEC_H

#include "lldb/Utility/AddressSpace.h"
#include "lldb/lldb-forward.h"
#include "lldb/lldb-types.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <optional>
#include <string>

namespace lldb_private {

/// \class AddressSpec AddressSpec.h "lldb/Target/AddressSpec.h"
/// An address specification structure powerful enough to represent any memory
/// reads from any kind of address space. This struct needs to handle all of the
/// arguments needed to read from:
/// - A load address to read from default address space.
/// - A load address + address space for reading from different address spaces.
/// - A file address + module for a file specific address in a module.
/// - lldb::addr_t + module + thread ID for TLS (Thread Local Storage)
class AddressSpec {
  /// Load address, file address or offset. If this optional has no value, then
  /// a constructor was called that failed to resolve.
  lldb::addr_t m_value; 
  /// The name of the address space to read from if the value is not empty.
  std::optional<std::string> m_addr_space_name;
  /// The address space integer if this has a value.
  std::optional<uint64_t> m_addr_space_id;
  /// A module might be required for thread local data for a module, or for
  /// address spaces that are thread specific.
  lldb::ModuleWP m_module_wp;
  /// A thread is needed for thread local data accesses where the m_value is
  /// an offset in the thread specific section for a module that is maintained
  /// by the dynamic loader, or for address spaces that are thread specific.
  lldb::ThreadWP m_thread_wp;
public:
  /// Construct an AddressSpec from a load address. Implicit so existing
  /// lldb::addr_t call sites keep working, as with upstream's ProcessAddress.
  AddressSpec(lldb::addr_t load_addr) : m_value(load_addr) {}

  /// Construct an AddressSpec from an address and address space integer
  /// idenentifier and an optional thread.
  ///
  /// This method should be used by clients that parse debug info or runtime
  /// information that contains the address space integer identifier in the
  /// serialized format.
  explicit AddressSpec(lldb::addr_t load_addr, std::optional<uint64_t> addr_space_id,
                       lldb::ThreadSP thread_sp = {}) : 
      m_value(load_addr), 
      m_addr_space_id(addr_space_id), 
      m_thread_wp(thread_sp) {}

  /// Construct an AddressSpec from an address and address space and an 
  /// optional thread.
  ///
  /// This method should be used by users when specifying options or address
  /// spaces by name as the users should not know about the numbering schemes
  /// for address spaces.
  AddressSpec(lldb::addr_t addr, 
              llvm::StringRef addr_space,
              lldb::ThreadSP thread_sp = {}) : 
      m_value(addr), 
      m_addr_space_name(addr_space.str()), 
      m_thread_wp(thread_sp) {}

  /// Construct an AddressSpec from a file address and its module.
  AddressSpec(lldb::addr_t file_addr, 
              lldb::ModuleSP module_sp) : 
      m_value(file_addr), m_module_wp(module_sp) {}

  /// Construct and AddressSpec from an offset + module + thread ID which 
  /// represents a threaad local storage address.
  AddressSpec(lldb::addr_t offset, 
              lldb::ModuleSP module_sp, 
              lldb::ThreadSP thread_sp) : 
      m_value(offset), m_module_wp(module_sp), m_thread_wp(thread_sp) {}
  
  /// Check if this address specification describes an address that is mapped
  /// into the default address space. The default address space indicates we
  /// should read memory from the process using the old APIs that take a 
  /// lldb::addr_t as a load address with no address space.
  bool IsInDefaultAddressSpace() const {
    // If we have an address space, then this address can't be in the default
    // address space.
    return !(m_addr_space_name.has_value() || m_addr_space_id.has_value());
  }

  /// See if this address spec can be converted a load adderess in the default
  /// address space. The call will resolve any AddressSpec that doesn't have
  /// an address space into a load address. If the address has an address space, 
  /// an error will be returned. Otherwise this method will resolve the address
  /// or return an error detailing why the address failed to resolve.
  ///
  /// \param[in] process The process to use when resolving this address.
  ///
  /// \param[out] load_addr The resolved load address to fill in. 
  ///
  /// \return
  ///     An error object. If the error is in a success state, \a load_addr was
  ///     successfully resolved. Otherwise the error states why the address 
  ///     couldn't be resolved. 

  llvm::Expected<lldb::addr_t> ResolveAddressInDefaultAddressSpace(
      lldb_private::Process &process) const;

  /// \return
  ///     The address value, which can be a load address, file address, or
  ///     offset depending on how this AddressSpec was constructed.
  uint64_t GetValue() const { return m_value; }

  /// \return
  ///     A StringRef to the address space name if it was specified via the
  ///     string-based constructor, or an empty StringRef if no name is set.
  llvm::StringRef GetSpaceName() const { 
    if (m_addr_space_name.has_value()) 
      return *m_addr_space_name;
    return llvm::StringRef();
  }

  /// \return
  ///     An optional containing the address space ID if this AddressSpec was
  ///     constructed with a numeric address space identifier, or std::nullopt
  ///     if no numeric ID is set.
  std::optional<uint64_t> GetSpaceId() const { return m_addr_space_id; }

  llvm::Expected<AddressSpaceInfo> GetAddressSpaceInfo(
      lldb_private::Process &process) const;

  // Return an error if this is module specific and the module has expired, 
  // otherwise return a ModuleSP, even if it is empty.
  llvm::Expected<lldb::ModuleSP> GetModule() const;

  // Return an error if this is thread specific and the thread has expired, 
  // otherwise return a ThreadSP, even if it is empty.
  llvm::Expected<lldb::ThreadSP> GetThread() const;

  /// True if both have the same value, address space, module and thread.
  bool operator==(const AddressSpec &rhs) const {
    return m_value == rhs.m_value &&
           m_addr_space_name == rhs.m_addr_space_name &&
           m_addr_space_id == rhs.m_addr_space_id &&
           !m_module_wp.owner_before(rhs.m_module_wp) &&
           !rhs.m_module_wp.owner_before(m_module_wp) &&
           !m_thread_wp.owner_before(rhs.m_thread_wp) &&
           !rhs.m_thread_wp.owner_before(m_thread_wp);
  }

  bool operator!=(const AddressSpec &rhs) const { return !(*this == rhs); }
};

} // namespace lldb_private

#endif // LLDB_TARGET_ADDRESSSPEC_H
