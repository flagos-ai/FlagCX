#include "xml.h"
#include "core.h"
#include "flagcx_common.h"
#include <ctype.h>
#include <fcntl.h>
#include <float.h>
#include <map>
#include <queue>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <cpuid.h>
#endif

/*******************/
/* XML File Parser */
/*******************/
flagcxResult_t xmlGetChar(FILE *file, char *c) {
  if (fread(c, 1, 1, file) == 0) {
    WARN("XML Parse : Unexpected EOF");
    return flagcxInternalError;
  }
  return flagcxSuccess;
}

static int pciBusIdDomainDigits(const char *busId) {
  if (busId == NULL)
    return 0;
  size_t length = strlen(busId);
  int domainDigits = length == 12 ? 4 : (length == 16 ? 8 : 0);
  if (domainDigits == 0 || busId[domainDigits] != ':' ||
      busId[domainDigits + 3] != ':' || busId[domainDigits + 6] != '.')
    return 0;
  for (size_t i = 0; i < length; i++) {
    if (i == (size_t)domainDigits || i == (size_t)domainDigits + 3 ||
        i == (size_t)domainDigits + 6)
      continue;
    if (!isxdigit((unsigned char)busId[i]))
      return 0;
  }
  return domainDigits;
}
static flagcxResult_t getPciPath(const char *busId, char **path) {
  if (path == NULL)
    return flagcxInvalidArgument;
  *path = NULL;
  int domainDigits = pciBusIdDomainDigits(busId);
  if (domainDigits == 0)
    return flagcxInvalidArgument;
  char lower[FLAGCX_DEVICE_PCI_BUSID_BUFFER_SIZE];
  size_t length = strlen(busId);
  for (size_t i = 0; i < length; i++)
    lower[i] = (char)tolower((unsigned char)busId[i]);
  lower[length] = '\0';
  char busPath[128];
  int written =
      snprintf(busPath, sizeof(busPath), "/sys/class/pci_bus/%.*s/../../%s",
               domainDigits + 3, lower, lower);
  if (written < 0 || (size_t)written >= sizeof(busPath))
    return flagcxInvalidArgument;
  *path = realpath(busPath, NULL);
  if (*path == NULL) {
    WARN("Could not find real path of %s", busPath);
    return flagcxSystemError;
  }
  return flagcxSuccess;
}

static bool xmlIsWhitespace(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

flagcxResult_t xmlGetValue(FILE *file, char *value, size_t valueSize,
                           char *last) {
  if (file == NULL || value == NULL || valueSize == 0 || last == NULL)
    return flagcxInvalidArgument;

  char c;
  FLAGCXCHECK(xmlGetChar(file, &c));
  while (xmlIsWhitespace(c))
    FLAGCXCHECK(xmlGetChar(file, &c));

  if (c == '"' || c == '\'') {
    const char quote = c;
    size_t length = 0;
    while (true) {
      FLAGCXCHECK(xmlGetChar(file, &c));
      if (c == quote)
        break;
      if (length >= valueSize - 1) {
        WARN("XML Parse : attribute value too long (max %zu)", valueSize - 1);
        return flagcxInternalError;
      }
      value[length++] = c;
    }
    value[length] = '\0';
    FLAGCXCHECK(xmlGetChar(file, last));
    return flagcxSuccess;
  }

#if INT_OK
  // Preserve support for legacy unquoted integer attributes.
  size_t length = 0;
  if (c == '-' || c == '+') {
    if (length >= valueSize - 1) {
      WARN("XML Parse : attribute value too long (max %zu)", valueSize - 1);
      return flagcxInternalError;
    }
    value[length++] = c;
    FLAGCXCHECK(xmlGetChar(file, &c));
  }
  if (c < '0' || c > '9') {
    WARN("XML Parse : expected a quoted value or an integer.");
    return flagcxInternalError;
  }
  do {
    if (length >= valueSize - 1) {
      WARN("XML Parse : attribute value too long (max %zu)", valueSize - 1);
      return flagcxInternalError;
    }
    value[length++] = c;
    FLAGCXCHECK(xmlGetChar(file, &c));
  } while (c >= '0' && c <= '9');
  value[length] = '\0';
  *last = c;
  return flagcxSuccess;
#else
  WARN("XML Parse : Expected (double or single) quote.");
  return flagcxInternalError;
#endif
}

flagcxResult_t xmlGetToken(FILE *file, char *name, char *value, char *last) {
  if (file == NULL || name == NULL || last == NULL)
    return flagcxInvalidArgument;

  char c;
  size_t length = 0;
  if (value == NULL) {
    // Element and closing-tag names.
    while (true) {
      FLAGCXCHECK(xmlGetChar(file, &c));
      if (c == '=') {
        name[length] = '\0';
        WARN("XML Parse : Unexpected value with name %s", name);
        return flagcxInternalError;
      }
      if (xmlIsWhitespace(c) || c == '>' || c == '/') {
        name[length] = '\0';
        *last = c;
        return flagcxSuccess;
      }
      if (length >= MAX_STR_LEN) {
        name[length] = '\0';
        WARN("Error : name %s too long (max %d)", name, MAX_STR_LEN);
        return flagcxInternalError;
      }
      name[length++] = c;
    }
  }

  // Attribute parsing starts after the separator already consumed by the
  // caller. Skip the remaining XML whitespace before reading the name.
  do {
    FLAGCXCHECK(xmlGetChar(file, &c));
  } while (xmlIsWhitespace(c));

  // A closing '>' or '/>' after whitespace means there are no more attributes.
  if (c == '>' || c == '/') {
    name[0] = '\0';
    *last = c;
    return flagcxSuccess;
  }

  // Read the attribute name. XML permits whitespace around '='.
  while (c != '=') {
    if (xmlIsWhitespace(c)) {
      do {
        FLAGCXCHECK(xmlGetChar(file, &c));
      } while (xmlIsWhitespace(c));
      if (c != '=') {
        name[length] = '\0';
        WARN("XML Parse : expected '=' after attribute %s", name);
        return flagcxInternalError;
      }
      break;
    }
    if (c == '>' || c == '/') {
      name[length] = '\0';
      WARN("XML Parse : expected '=' after attribute %s", name);
      return flagcxInternalError;
    }
    if (length >= MAX_STR_LEN) {
      name[length] = '\0';
      WARN("Error : name %s too long (max %d)", name, MAX_STR_LEN);
      return flagcxInternalError;
    }
    name[length++] = c;
    FLAGCXCHECK(xmlGetChar(file, &c));
  }

  if (length == 0) {
    WARN("XML Parse : empty attribute name");
    return flagcxInternalError;
  }
  name[length] = '\0';
  return xmlGetValue(file, value, MAX_STR_LEN + 1, last);
}

// Shift the 3-chars string by one char and append c at the end
#define SHIFT_APPEND(s, c)                                                     \
  do {                                                                         \
    s[0] = s[1];                                                               \
    s[1] = s[2];                                                               \
    s[2] = c;                                                                  \
  } while (0)
flagcxResult_t xmlSkipComment(FILE *file, char *start, char next) {
  // Start from something neutral with \0 at the end.
  char end[4] = "...";

  // Inject all trailing chars from previous reads. We don't need
  // to check for --> here because there cannot be a > in the name.
  for (int i = 0; i < strlen(start); i++)
    SHIFT_APPEND(end, start[i]);
  SHIFT_APPEND(end, next);

  // Stop when we find "-->"
  while (strcmp(end, "-->") != 0) {
    int c;
    if (fread(&c, 1, 1, file) != 1) {
      WARN("XML Parse error : unterminated comment");
      return flagcxInternalError;
    }
    SHIFT_APPEND(end, c);
  }
  return flagcxSuccess;
}

flagcxResult_t xmlGetNode(FILE *file, struct flagcxXmlNode *node) {
  node->type = NODE_TYPE_NONE;
  char c = ' ';
  while (xmlIsWhitespace(c)) {
    if (fread(&c, 1, 1, file) == 0)
      return flagcxSuccess;
  }
  if (c != '<') {
    WARN("XML Parse error : expecting '<', got '%c'", c);
    return flagcxInternalError;
  }
  // Read XML element name
  FLAGCXCHECK(xmlGetToken(file, node->name, NULL, &c));

  // Check for comments
  if (strncmp(node->name, "!--", 3) == 0) {
    FLAGCXCHECK(xmlSkipComment(file, node->name + 3, c));
    return xmlGetNode(file, node);
  }

  // Check for closing tag
  if (node->name[0] == '\0' && c == '/') {
    node->type = NODE_TYPE_CLOSE;
    // Re-read the name, we got '/' in the first call
    FLAGCXCHECK(xmlGetToken(file, node->name, NULL, &c));
    while (xmlIsWhitespace(c))
      FLAGCXCHECK(xmlGetChar(file, &c));
    if (c != '>') {
      WARN("XML Parse error : unexpected trailing %c in closing tag %s", c,
           node->name);
      return flagcxInternalError;
    }
    return flagcxSuccess;
  }

  node->type = NODE_TYPE_OPEN;

  // Get Attributes
  int a = 0;
  while (xmlIsWhitespace(c)) {
    FLAGCXCHECK(
        xmlGetToken(file, node->attrs[a].key, node->attrs[a].value, &c));
    if (node->attrs[a].key[0] == '\0')
      break;
    if (a == MAX_ATTR_COUNT) {
      INFO(FLAGCX_GRAPH, "XML Parse : Ignoring extra attributes (max %d)",
           MAX_ATTR_COUNT);
      // Keep consuming extra attributes in the scratch slot.
    } else {
      a++;
    }
  }
  node->nAttrs = a;
  if (c == '/') {
    node->type = NODE_TYPE_SINGLE;
    char str[MAX_STR_LEN + 1];
    FLAGCXCHECK(xmlGetToken(file, str, NULL, &c));
  }
  if (c != '>') {
    WARN("XML Parse : expected >, got '%c'", c);
    return flagcxInternalError;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxTopoGetStrFromSys(const char *path, const char *fileName,
                                       char *strValue) {
  char filePath[PATH_MAX];
  sprintf(filePath, "%s/%s", path, fileName);
  int offset = 0;
  FILE *file;
  if ((file = fopen(filePath, "r")) != NULL) {
    while (feof(file) == 0 && ferror(file) == 0 && offset < MAX_STR_LEN) {
      int len = fread(strValue + offset, 1, MAX_STR_LEN - offset, file);
      offset += len;
    }
    fclose(file);
  }
  if (offset == 0) {
    strValue[0] = '\0';
    INFO(FLAGCX_GRAPH, "Topology detection : could not read %s, ignoring",
         filePath);
  } else {
    strValue[offset - 1] = '\0';
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxTopoSetAttrFromSys(struct flagcxXmlNode *pciNode,
                                        const char *path, const char *fileName,
                                        const char *attrName) {
  char strValue[MAX_STR_LEN];
  FLAGCXCHECK(flagcxTopoGetStrFromSys(path, fileName, strValue));
  if (strValue[0] != '\0') {
    FLAGCXCHECK(xmlSetAttr(pciNode, attrName, strValue));
  }
  INFO(FLAGCX_GRAPH, "Read from sys %s/%s -> %s=%s", path, fileName, attrName,
       strValue);
  return flagcxSuccess;
}

flagcxResult_t flagcxTopoGetPciNode(struct flagcxXml *xml, const char *busId,
                                    struct flagcxXmlNode **pciNode) {
  FLAGCXCHECK(xmlFindTagKv(xml, "pci", pciNode, "busid", busId));
  if (*pciNode == NULL) {
    FLAGCXCHECK(xmlAddNode(xml, NULL, "pci", pciNode));
    FLAGCXCHECK(xmlSetAttr(*pciNode, "busid", busId));
  }

  return flagcxSuccess;
}

// Check whether a path component is a four- or eight-digit-domain BDF.
int checkBDFFormat(char *bdf) { return pciBusIdDomainDigits(bdf) != 0; }

// TODO: it would be better if we have a device handle and can call APIs to get
// Apu information using that device handle
flagcxResult_t flagcxTopoGetXmlFromApu(struct flagcxXmlNode *pciNode,
                                       struct flagcxXml *xml,
                                       struct flagcxXmlNode **apuNodeRet) {
  struct flagcxXmlNode *apuNode = NULL;
  FLAGCXCHECK(xmlGetSub(pciNode, "apu", &apuNode));
  if (apuNode == NULL) {
    FLAGCXCHECK(xmlAddNode(xml, pciNode, "apu", &apuNode));
  }
  // TODO: maybe add vendor information to the xml node in the future
  *apuNodeRet = apuNode;
  return flagcxSuccess;
}

flagcxResult_t flagcxTopoGetXmlFromCpu(struct flagcxXmlNode *cpuNode,
                                       struct flagcxXml *xml) {
  int index;
  FLAGCXCHECK(xmlGetAttrIndex(cpuNode, "affinity", &index));
  if (index == -1) {
    const char *numaId;
    FLAGCXCHECK(xmlGetAttr(cpuNode, "numaid", &numaId));
    if (numaId == NULL) {
      WARN("GetXmlFromCpu : could not find CPU numa ID.");
      return flagcxInternalError;
    }
    // Unknown NUMA has no node cpumap; leave affinity unspecified.
    if (strcmp(numaId, "-1") != 0) {
      char cpumaskPath[] = "/sys/devices/system/node/node0000";
      sprintf(cpumaskPath, "/sys/devices/system/node/node%s", numaId);
      FLAGCXCHECK(
          flagcxTopoSetAttrFromSys(cpuNode, cpumaskPath, "cpumap", "affinity"));
    }
  }

  FLAGCXCHECK(xmlGetAttrIndex(cpuNode, "arch", &index));
  if (index == -1) {
    // Fill CPU type / vendor / model
#if defined(__PPC__)
    FLAGCXCHECK(xmlSetAttr(cpuNode, "arch", "ppc64"));
#elif defined(__aarch64__)
    FLAGCXCHECK(xmlSetAttr(cpuNode, "arch", "arm64"));
#elif defined(__x86_64__)
    FLAGCXCHECK(xmlSetAttr(cpuNode, "arch", "x86_64"));
#endif
  }

#if defined(__x86_64__)
  FLAGCXCHECK(xmlGetAttrIndex(cpuNode, "vendor", &index));
  if (index == -1) {
    union {
      struct {
        // CPUID 0 String register order
        uint32_t ebx;
        uint32_t edx;
        uint32_t ecx;
      };
      char vendor[12];
    } cpuid0;

    unsigned unused;
    __cpuid(0, unused, cpuid0.ebx, cpuid0.ecx, cpuid0.edx);
    char vendor[13];
    strncpy(vendor, cpuid0.vendor, 12);
    vendor[12] = '\0';
    FLAGCXCHECK(xmlSetAttr(cpuNode, "vendor", vendor));
  }

  FLAGCXCHECK(xmlGetAttrIndex(cpuNode, "familyid", &index));
  if (index == -1) {
    union {
      struct {
        unsigned steppingId : 4;
        unsigned modelId : 4;
        unsigned familyId : 4;
        unsigned processorType : 2;
        unsigned resv0 : 2;
        unsigned extModelId : 4;
        unsigned extFamilyId : 8;
        unsigned resv1 : 4;
      };
      uint32_t val;
    } cpuid1;
    unsigned unused;
    __cpuid(1, cpuid1.val, unused, unused, unused);
    int familyId = cpuid1.familyId + (cpuid1.extFamilyId << 4);
    int modelId = cpuid1.modelId + (cpuid1.extModelId << 4);
    FLAGCXCHECK(xmlSetAttrInt(cpuNode, "familyid", familyId));
    FLAGCXCHECK(xmlSetAttrInt(cpuNode, "modelid", modelId));
  }
#endif
  return flagcxSuccess;
}

static flagcxResult_t
flagcxTopoGetOrCreateUnknownCpu(struct flagcxXml *xml,
                                struct flagcxXmlNode **cpu) {
  FLAGCXCHECK(xmlFindTagKv(xml, "cpu", cpu, "numaid", "-1"));
  if (*cpu)
    return flagcxSuccess;

  struct flagcxXmlNode *system = NULL;
  FLAGCXCHECK(xmlFindTag(xml, "system", &system));
  if (!system)
    return flagcxInternalError;
  FLAGCXCHECK(xmlAddNode(xml, system, "cpu", cpu));
  FLAGCXCHECK(xmlSetAttrLong(*cpu, "host_hash", getHostHash()));
  FLAGCXCHECK(xmlSetAttr(*cpu, "numaid", "-1"));
  return flagcxTopoGetXmlFromCpu(*cpu, xml);
}

flagcxResult_t flagcxTopoGetXmlFromSys(struct flagcxXmlNode *pciNode,
                                       struct flagcxXml *xml) {
  const char *busId;
  FLAGCXCHECK(xmlGetAttr(pciNode, "busid", &busId));
  char *path = NULL;
  getPciPath(busId, &path);

  if (path) {
    FLAGCXCHECK(flagcxTopoSetAttrFromSys(pciNode, path, "class", "class"));
  }
  int index;
  FLAGCXCHECK(xmlGetAttrIndex(pciNode, "vendor", &index));
  if (index == -1) {
    if (path)
      flagcxTopoSetAttrFromSys(pciNode, path, "vendor", "vendor");
  }
  FLAGCXCHECK(xmlGetAttrIndex(pciNode, "device", &index));
  if (index == -1) {
    if (path)
      flagcxTopoSetAttrFromSys(pciNode, path, "device", "device");
  }
  FLAGCXCHECK(xmlGetAttrIndex(pciNode, "subsystem_vendor", &index));
  if (index == -1) {
    if (path)
      flagcxTopoSetAttrFromSys(pciNode, path, "subsystem_vendor",
                               "subsystem_vendor");
  }
  FLAGCXCHECK(xmlGetAttrIndex(pciNode, "subsystem_device", &index));
  if (index == -1) {
    if (path)
      flagcxTopoSetAttrFromSys(pciNode, path, "subsystem_device",
                               "subsystem_device");
  }
  flagcxTopoSetAttrFromSys(pciNode, path, "max_link_speed", "link_speed");
  flagcxTopoSetAttrFromSys(pciNode, path, "max_link_width", "link_width");

  struct flagcxXmlNode *parent = pciNode->parent;
  if (parent == NULL) {
    // try to find the parent along the pci path
    if (path) {
      // Save that for later in case next step is a CPU
      char numaIdStr[MAX_STR_LEN];
      FLAGCXCHECK(flagcxTopoGetStrFromSys(path, "numa_node", numaIdStr));

      // Go up one level in the PCI tree. Rewind two "/" and follow the upper
      // PCI switch, or stop if we reach a CPU root complex.
      int slashCount = 0;
      int parentOffset;
      for (parentOffset = strlen(path) - 1; parentOffset > 0; parentOffset--) {
        if (path[parentOffset] == '/') {
          slashCount++;
          path[parentOffset] = '\0';
          int start = parentOffset - 1;
          while (start > 0 && path[start] != '/')
            start--;
          // Check whether the parent path looks like "BBBB:BB:DD.F" or not.
          if (checkBDFFormat(path + start + 1) == 0) {
            // This a CPU root complex. Create a CPU tag and stop there.
            struct flagcxXmlNode *topNode;
            FLAGCXCHECK(xmlFindTag(xml, "system", &topNode));
            FLAGCXCHECK(
                xmlGetSubKv(topNode, "cpu", &parent, "numaid", numaIdStr));
            if (parent == NULL) {
              FLAGCXCHECK(xmlAddNode(xml, topNode, "cpu", &parent));
              FLAGCXCHECK(xmlSetAttrLong(parent, "host_hash", getHostHash()));
              FLAGCXCHECK(xmlSetAttr(parent, "numaid", numaIdStr));
            }
          } else if (slashCount == 2) {
            // Continue on the upper PCI switch
            for (int i = strlen(path) - 1; i > 0; i--) {
              if (path[i] == '/') {
                FLAGCXCHECK(
                    xmlFindTagKv(xml, "pci", &parent, "busid", path + i + 1));
                if (parent == NULL) {
                  FLAGCXCHECK(xmlAddNode(xml, NULL, "pci", &parent));
                  FLAGCXCHECK(xmlSetAttr(parent, "busid", path + i + 1));
                }
                break;
              }
            }
          }
        }
        if (parent)
          break;
      }
    } else {
      FLAGCXCHECK(flagcxTopoGetOrCreateUnknownCpu(xml, &parent));
    }
    pciNode->parent = parent;
    // Keep PCI sub devices ordered by PCI Bus ID (Issue #820)
    int subIndex = parent->nSubs;
    const char *newBusId;
    FLAGCXCHECK(xmlGetAttrStr(pciNode, "busid", &newBusId));
    for (int s = 0; s < parent->nSubs; s++) {
      const char *busId;
      FLAGCXCHECK(xmlGetAttr(parent->subs[s], "busid", &busId));
      if (busId != NULL && strcmp(newBusId, busId) < 0) {
        subIndex = s;
        break;
      }
    }
    if (parent->nSubs == MAX_SUBS) {
      WARN("Error : XML parser is limited to %d subnodes", MAX_SUBS);
      return flagcxInternalError;
    }
    for (int s = parent->nSubs; s > subIndex; s--)
      parent->subs[s] = parent->subs[s - 1];
    parent->subs[subIndex] = pciNode;
    parent->nSubs++;
  }
  if (strcmp(parent->name, "pci") == 0) {
    FLAGCXCHECK(flagcxTopoGetXmlFromSys(parent, xml));
  } else if (strcmp(parent->name, "cpu") == 0) {
    FLAGCXCHECK(flagcxTopoGetXmlFromCpu(parent, xml));
  }
  free(path);
  return flagcxSuccess;
}

flagcxResult_t flagcxTopoFillApu(struct flagcxXml *xml, const char *busId,
                                 struct flagcxXmlNode **gpuNode) {
  struct flagcxXmlNode *pciNode;
  INFO(FLAGCX_INIT, "creating xml pci node for busId [%s]", busId);
  FLAGCXCHECK(flagcxTopoGetPciNode(xml, busId, &pciNode));
  FLAGCXCHECK(flagcxTopoGetXmlFromSys(pciNode, xml));
  INFO(FLAGCX_INIT, "creating xml apu node for busId [%s]", busId);
  FLAGCXCHECK(flagcxTopoGetXmlFromApu(pciNode, xml, gpuNode));
  return flagcxSuccess;
}

// Returns the subsystem name of a path, i.e. the end of the path
// where sysPath/subsystem points to.
flagcxResult_t flagcxTopoGetSubsystem(const char *sysPath, char *subSys) {
  char subSysPath[PATH_MAX];
  sprintf(subSysPath, "%s/subsystem", sysPath);
  char *path = realpath(subSysPath, NULL);
  if (path == NULL) {
    subSys[0] = '\0';
  } else {
    int offset;
    for (offset = strlen(path); offset > 0 && path[offset] != '/'; offset--)
      ;
    strcpy(subSys, path + offset + 1);
    free(path);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxTopoFillNet(struct flagcxXml *xml, const char *pciPath,
                                 const char *netName,
                                 struct flagcxXmlNode **netNode) {
  FLAGCXCHECK(xmlFindTagKv(xml, "net", netNode, "name", netName));
  if (*netNode != NULL)
    return flagcxSuccess;
  return flagcxTopoAppendNet(xml, pciPath, netName, netNode);
}

flagcxResult_t flagcxTopoAppendNet(struct flagcxXml *xml, const char *pciPath,
                                   const char *netName,
                                   struct flagcxXmlNode **netNode) {
  const char *pciSysPath = pciPath && *pciPath ? pciPath : NULL;
  if (pciSysPath) {
    char subSystem[PATH_MAX];
    INFO(FLAGCX_INIT, "gettting subsystem for pciPath [%s]", pciSysPath);
    FLAGCXCHECK(flagcxTopoGetSubsystem(pciSysPath, subSystem));
    if (strcmp(subSystem, "pci") != 0) {
      INFO(FLAGCX_GRAPH,
           "Topology detection: network path %s is not a PCI device (%s). "
           "Attaching to first CPU",
           pciSysPath, subSystem);
      pciSysPath = NULL;
    }
  }

  struct flagcxXmlNode *parent = NULL;
  if (pciSysPath) {
    INFO(FLAGCX_INIT, "getting parent pci node for nic");
    char busId[FLAGCX_DEVICE_PCI_BUSID_BUFFER_SIZE];
    const char *basename = strrchr(pciSysPath, '/');
    if (basename == NULL)
      return flagcxInvalidArgument;
    int written = snprintf(busId, sizeof(busId), "%s", basename + 1);
    if (written < 0 || (size_t)written >= sizeof(busId))
      return flagcxInvalidArgument;
    INFO(FLAGCX_INIT, "busId for parent pci node is [%s]", busId);
    FLAGCXCHECK(flagcxTopoGetPciNode(xml, busId, &parent));
    FLAGCXCHECK(flagcxTopoGetXmlFromSys(parent, xml));
  } else {
    // A virtual NIC can be the first device on a host without GPUs.
    FLAGCXCHECK(xmlFindTag(xml, "cpu", &parent));
    if (!parent)
      FLAGCXCHECK(flagcxTopoGetOrCreateUnknownCpu(xml, &parent));
  }

  struct flagcxXmlNode *nicNode = NULL;
  FLAGCXCHECK(xmlGetSub(parent, "nic", &nicNode));
  if (nicNode == NULL) {
    FLAGCXCHECK(xmlAddNode(xml, parent, "nic", &nicNode));
  }

  FLAGCXCHECK(xmlAddNode(xml, nicNode, "net", netNode));
  FLAGCXCHECK(xmlSetAttr(*netNode, "name", netName));
  return flagcxSuccess;
}

flagcxResult_t flagcxTopoDumpXmlRec(int indent, FILE *file,
                                    struct flagcxXmlNode *node) {
  for (int i = 0; i < indent; i++)
    fprintf(file, " ");
  fprintf(file, "<%s", node->name);

  for (int a = 0; a < node->nAttrs; a++) {
    fprintf(file, " %s=\"%s\"", node->attrs[a].key, node->attrs[a].value);
  }
  if (node->nSubs == 0) {
    fprintf(file, "/>\n");
  } else {
    fprintf(file, ">\n");
    for (int s = 0; s < node->nSubs; s++) {
      FLAGCXCHECK(flagcxTopoDumpXmlRec(indent + 2, file, node->subs[s]));
    }
    for (int i = 0; i < indent; i++)
      fprintf(file, " ");
    fprintf(file, "</%s>\n", node->name);
  }
  return flagcxSuccess;
}

typedef flagcxResult_t (*xmlHandlerFunc_t)(FILE *, struct flagcxXml *,
                                           struct flagcxXmlNode *);

struct xmlHandler {
  const char *name;
  xmlHandlerFunc_t func;
};

flagcxResult_t xmlLoadSub(FILE *file, struct flagcxXml *xml,
                          struct flagcxXmlNode *head,
                          struct xmlHandler handlers[], int nHandlers) {
  if (head && head->type == NODE_TYPE_SINGLE)
    return flagcxSuccess;
  while (1) {
    if (xml->maxIndex == xml->maxNodes) {
      WARN("Error : XML parser is limited to %d nodes", xml->maxNodes);
      return flagcxInternalError;
    }
    struct flagcxXmlNode *node = xml->nodes + xml->maxIndex;
    memset(node, 0, sizeof(struct flagcxXmlNode));
    FLAGCXCHECK(xmlGetNode(file, node));
    if (node->type == NODE_TYPE_NONE) {
      if (head) {
        WARN("XML Parse : unterminated %s", head->name);
        return flagcxInternalError;
      } else {
        // All done
        return flagcxSuccess;
      }
    }
    if (head && node->type == NODE_TYPE_CLOSE) {
      if (strcmp(node->name, head->name) != 0) {
        WARN("XML Mismatch : %s / %s", head->name, node->name);
        return flagcxInternalError;
      }
      return flagcxSuccess;
    }
    int found = 0;
    for (int h = 0; h < nHandlers; h++) {
      if (strcmp(node->name, handlers[h].name) == 0) {
        if (head) {
          if (head->nSubs == MAX_SUBS) {
            WARN("Error : XML parser is limited to %d subnodes", MAX_SUBS);
            return flagcxInternalError;
          }
          head->subs[head->nSubs++] = node;
        }
        node->parent = head;
        node->nSubs = 0;
        xml->maxIndex++;
        FLAGCXCHECK(handlers[h].func(file, xml, node));
        found = 1;
        break;
      }
    }
    if (!found) {
      if (nHandlers)
        INFO(FLAGCX_GRAPH, "Ignoring element %s", node->name);
      FLAGCXCHECK(xmlLoadSub(file, xml, node, NULL, 0));
    }
  }
}

/****************************************/
/* Parser rules for our specific format */
/****************************************/
flagcxResult_t flagcxTopoXmlLoadGpu(FILE *file, struct flagcxXml *xml,
                                    struct flagcxXmlNode *head) {
  FLAGCXCHECK(xmlLoadSub(file, xml, head, NULL, 0));
  return flagcxSuccess;
}

flagcxResult_t flagcxTopoXmlLoadSystem(FILE *file, struct flagcxXml *xml,
                                       struct flagcxXmlNode *head) {
  int version;
  FLAGCXCHECK(xmlGetAttrInt(head, "version", &version));
  if (version != FLAGCX_TOPO_XML_VERSION) {
    WARN("XML Topology has wrong version %d, %d needed", version,
         FLAGCX_TOPO_XML_VERSION);
    return flagcxInvalidUsage;
  }
  const char *name;
  FLAGCXCHECK(xmlGetAttr(head, "name", &name));
  if (name != NULL)
    INFO(FLAGCX_GRAPH, "Loading topology %s", name);
  else
    INFO(FLAGCX_GRAPH, "Loading unnamed topology");

  struct xmlHandler handlers[] = {{"gpu", flagcxTopoXmlLoadGpu}};
  FLAGCXCHECK(xmlLoadSub(file, xml, head, handlers, 1));
  return flagcxSuccess;
}

flagcxResult_t flagcxTopoGetXmlFromFile(const char *xmlTopoFile,
                                        struct flagcxXml *xml, int warn) {
  FILE *file = fopen(xmlTopoFile, "r");
  if (file == NULL) {
    if (warn) {
      WARN("Could not open XML topology file %s : %s", xmlTopoFile,
           strerror(errno));
    }
    return flagcxSuccess;
  }
  INFO(FLAGCX_GRAPH, "Loading topology file %s", xmlTopoFile);
  struct xmlHandler handlers[] = {{"system", flagcxTopoXmlLoadSystem}};
  xml->maxIndex = 0;
  flagcxResult_t result = xmlLoadSub(file, xml, NULL, handlers, 1);
  if (fclose(file) != 0 && result == flagcxSuccess) {
    WARN("Unable to close XML topology file %s", xmlTopoFile);
    return flagcxSystemError;
  }
  return result;
}

flagcxResult_t flagcxTopoDumpXmlToFile(const char *xmlTopoFile,
                                       struct flagcxXml *xml) {
  // TODO: clear file content if file is not empty
  FILE *file = fopen(xmlTopoFile, "w");
  if (file == NULL) {
    WARN("Unable to open %s, not dumping topology.", xmlTopoFile);
    return flagcxSuccess;
  }
  FLAGCXCHECK(flagcxTopoDumpXmlRec(0, file, xml->nodes));
  fclose(file);
  return flagcxSuccess;
}

flagcxResult_t xmlGetApuByIndex(struct flagcxXml *xml, int apu,
                                struct flagcxXmlNode **apuNode) {
  // iterate through all nodes in xml and find the apuNode with logical index ==
  // apu
  for (int i = 0; i < xml->maxIndex; i++) {
    struct flagcxXmlNode *n = xml->nodes + i;
    if (strcmp(n->name, "apu") == 0) {
      int value = 0;
      FLAGCXCHECK(xmlGetAttrInt(n, "dev", &value));
      if (value == apu) {
        *apuNode = n;
        return flagcxSuccess;
      }
    }
  }

  return flagcxSuccess;
}

flagcxResult_t xmlFindClosestNetUnderCpu(struct flagcxXml *xml,
                                         struct flagcxXmlNode *apuNode,
                                         struct flagcxXmlNode **retNet) {
  INFO(FLAGCX_INIT, "searching for local net node under one cpu node");
  std::queue<struct flagcxXmlNode *> nodeQueue;
  std::map<struct flagcxXmlNode *, bool> visited;
  nodeQueue.push(apuNode);
  visited[apuNode] = true;
  while (!nodeQueue.empty()) {
    struct flagcxXmlNode *node = nodeQueue.front();
    nodeQueue.pop();
    // INFO(FLAGCX_INIT, "node name = %s", node->name);
    if (strcmp(node->name, "system") == 0) {
      // do not go through root node, we are searching under one cpu node
      continue;
    }
    if (strcmp(node->name, "net") == 0) {
      // found a net node
      *retNet = node;
      break;
    }
    // push parent if parent is not visited
    if (node->parent && !visited[node->parent]) {
      nodeQueue.push(node->parent);
      visited[node->parent] = true;
    }
    // push children if children are not visited
    for (int i = 0; i < node->nSubs; i++) {
      if (!visited[node->subs[i]]) {
        nodeQueue.push(node->subs[i]);
        visited[node->subs[i]] = true;
      }
    }
  }
  return flagcxSuccess;
}

flagcxResult_t xmlFindClosestNetUnderServer(struct flagcxXml *xml,
                                            struct flagcxXmlNode *apuNode,
                                            struct flagcxXmlNode **retNet) {
  INFO(FLAGCX_INIT, "searching for local net node under one server");
  std::queue<struct flagcxXmlNode *> nodeQueue;
  std::map<struct flagcxXmlNode *, bool> visited;
  nodeQueue.push(apuNode);
  visited[apuNode] = true;
  while (!nodeQueue.empty()) {
    struct flagcxXmlNode *node = nodeQueue.front();
    nodeQueue.pop();
    if (strcmp(node->name, "net") == 0) {
      // found a net node
      *retNet = node;
      break;
    }
    // push parent if parent is not visited
    if (node->parent && !visited[node->parent]) {
      nodeQueue.push(node->parent);
      visited[node->parent] = true;
    }
    // push children if children are not visited
    for (int i = 0; i < node->nSubs; i++) {
      if (!visited[node->subs[i]]) {
        nodeQueue.push(node->subs[i]);
        visited[node->subs[i]] = true;
      }
    }
  }
  return flagcxSuccess;
}
