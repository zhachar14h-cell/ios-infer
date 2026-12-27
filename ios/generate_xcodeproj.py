#!/usr/bin/env python3
"""Generate the shared iOS project using only the Python standard library."""
from hashlib import sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

IOS = Path(__file__).resolve().parent
NAME = 'Qwen4iOS'
PROJECT = IOS / (NAME + '.xcodeproj')
APP = NAME + 'App/'
ENGINE = ['format.cpp', 'io_streamer.cpp', 'metal_context.mm', 'kernels.mm',
          'model.mm', 'prefix_cache.cpp', 'mtp_speculative.mm', 'tokenizer.mm', 'vision.mm']
SHADER = '../src/shaders/qwen4_kernels.metal'
VISION_SHADER = '../src/shaders/qwen4_vision.metal'
# Metal 4 is compiled at runtime on supported GPUs. Keep it out of the iOS 18 library.
MPP_SHADER = '../src/shaders/qwen4_kernels_mpp.metal'
SOURCES = ['../src/' + path for path in ENGINE] + [
    SHADER, VISION_SHADER, APP + 'EngineBridge.mm', APP + 'ConversationStore.swift',
    APP + NAME + 'App.swift']
INFO = APP + 'Info.plist'
RIGHTS = APP + NAME + '.entitlements'
HEADER = APP + NAME + '-Bridging-Header.h'
FRAMEWORKS = ['Foundation', 'Metal', 'UIKit', 'SwiftUI', 'ImageIO', 'CoreGraphics',
              'PhotosUI', 'UniformTypeIdentifiers']
TYPES = {'.cpp': 'sourcecode.cpp.cpp', '.mm': 'sourcecode.cpp.objcpp', '.metal': 'sourcecode.metal',
         '.swift': 'sourcecode.swift', '.h': 'sourcecode.c.h', '.plist': 'text.plist.xml',
         '.entitlements': 'text.plist.entitlements'}


def identifier(key):
    return sha256(('Qwen4iOS/' + key).encode()).hexdigest()[:24].upper()


def openstep(value, depth=0):
    """Quote paths, macros, shell code and any punctuation outside the atom grammar."""
    indent = '\t' * depth
    if isinstance(value, dict):
        items = ['\t' + indent + k + ' = ' + openstep(v, depth + 1) + ';\n' for k, v in value.items()]
        return '{\n' + ''.join(items) + indent + '}'
    if isinstance(value, list):
        return '(' + ', '.join(openstep(v, depth + 1) for v in value) + ')'
    if re.fullmatch(r'[A-Za-z0-9_.]+', str(value)):
        return str(value)
    return json.dumps(value)


def project():
    objects = {}

    def add(key, isa, **fields):
        uid = identifier(key)
        if uid in objects:
            raise ValueError('Duplicate object ' + key)
        objects[uid] = dict(isa=isa, **fields)
        return uid

    def group(name, children):
        return add('group/' + name, 'PBXGroup', name=name, children=children, sourceTree='<group>')

    def phase(key, kind, paths, **fields):
        files = [add('build/' + key + '/' + p, 'PBXBuildFile', fileRef=refs[p]) for p in paths]
        return add(key, 'PBX' + kind + 'BuildPhase', buildActionMask=2147483647, files=files,
                   runOnlyForDeploymentPostprocessing=0, **fields)

    def configs(scope, settings):
        ids = []
        for name in ['Debug', 'Release']:
            opts = settings.copy()
            if scope == 'target':
                debug = name == 'Debug'
                opts.update(GCC_OPTIMIZATION_LEVEL='0' if debug else '3',
                            SWIFT_OPTIMIZATION_LEVEL='-Onone' if debug else '-O',
                            DEBUG_INFORMATION_FORMAT='dwarf' if debug else 'dwarf-with-dsym')
                if debug:
                    opts.update(SWIFT_ACTIVE_COMPILATION_CONDITIONS='DEBUG', ENABLE_TESTABILITY='YES')
            ids.append(add(scope + name, 'XCBuildConfiguration', name=name, buildSettings=opts))
        return add(scope + '/configs', 'XCConfigurationList', buildConfigurations=ids,
                   defaultConfigurationIsVisible=0, defaultConfigurationName='Release')

    refs = {}
    for path in SOURCES + [MPP_SHADER, APP + 'EngineBridge.h', HEADER, INFO, RIGHTS]:
        if not (IOS / path).is_file():
            raise FileNotFoundError(path)
        refs[path] = add(path, 'PBXFileReference', lastKnownFileType=TYPES[Path(path).suffix],
                         name=Path(path).name, path=path, sourceTree='SOURCE_ROOT')
    app_files = group('Qwen4iOSApp', [v for k, v in refs.items() if k.startswith(APP)])
    engine = group('Engine', [v for k, v in refs.items() if k.startswith('../src/')])
    for name in FRAMEWORKS:
        path = 'System/Library/Frameworks/' + name + '.framework'
        refs[name] = add(name, 'PBXFileReference', lastKnownFileType='wrapper.framework',
                         name=name + '.framework', path=path, sourceTree='SDKROOT')
    frameworks = group('Frameworks', [refs[name] for name in FRAMEWORKS])
    product = add('app', 'PBXFileReference', explicitFileType='wrapper.application', includeInIndex=0,
                  path=NAME + '.app', sourceTree='BUILT_PRODUCTS_DIR')
    products = group('Products', [product])
    main = add('main', 'PBXGroup', children=[app_files, engine, frameworks, products], sourceTree='<group>')

    phases = [phase('sources', 'Sources', SOURCES), phase('link', 'Frameworks', FRAMEWORKS),
              phase('fallback', 'CopyFiles', [SHADER, VISION_SHADER, MPP_SHADER],
                    name='Bundle runtime Metal source', dstPath='', dstSubfolderSpec=7)]
    defaults = configs('project', dict(SDKROOT='iphoneos', IPHONEOS_DEPLOYMENT_TARGET='18.0',
                                      CLANG_ENABLE_MODULES='YES', CLANG_ENABLE_OBJC_ARC='YES',
                                      CLANG_CXX_LANGUAGE_STANDARD='c++20', CLANG_CXX_LIBRARY='libc++',
                                      GCC_ENABLE_CPP_EXCEPTIONS='YES', SWIFT_VERSION='5.0'))
    target_config = configs('target', dict(
        PRODUCT_NAME='$(TARGET_NAME)', PRODUCT_BUNDLE_IDENTIFIER='org.qwen4ios.Qwen4iOS',
        CURRENT_PROJECT_VERSION='1', MARKETING_VERSION='1.0', CODE_SIGN_STYLE='Automatic',
        CODE_SIGN_ENTITLEMENTS=RIGHTS, GENERATE_INFOPLIST_FILE='NO', INFOPLIST_FILE=INFO,
        SWIFT_OBJC_BRIDGING_HEADER=HEADER, SWIFT_STRICT_CONCURRENCY='complete', TARGETED_DEVICE_FAMILY='1,2',
        SUPPORTED_PLATFORMS='iphoneos iphonesimulator', SUPPORTS_MACCATALYST='NO',
        HEADER_SEARCH_PATHS=['$(inherited)', '$(SRCROOT)/../include', '$(SRCROOT)/../src', '$(DERIVED_FILE_DIR)'],
        LD_RUNPATH_SEARCH_PATHS=['$(inherited)', '@executable_path/Frameworks'],
        # Match MetalContext's tested Phase 4 math and run the FP16 probe at load.
        MTL_FAST_MATH='YES'))
    target = add('target', 'PBXNativeTarget', name=NAME, productName=NAME, productReference=product,
                 productType='com.apple.product-type.application', buildPhases=phases,
                 buildConfigurationList=target_config, buildRules=[], dependencies=[])
    root = add('project', 'PBXProject', buildConfigurationList=defaults, compatibilityVersion='Xcode 14.0',
               developmentRegion='en', hasScannedForEncodings=0, knownRegions=['en', 'Base'],
               mainGroup=main, productRefGroup=products, projectDirPath='', projectRoot='', targets=[target],
               attributes=dict(BuildIndependentTargetsInParallel='YES', LastUpgradeCheck='1600',
                               TargetAttributes={target: dict(CreatedOnToolsVersion='16.0')}))
    return dict(archiveVersion=1, classes={}, objectVersion=56, objects=objects, rootObject=root)


def scheme():
    def reference(parent):
        ET.SubElement(parent, 'BuildableReference', BuildableIdentifier='primary',
                      BlueprintIdentifier=identifier('target'), BuildableName=NAME + '.app',
                      BlueprintName=NAME, ReferencedContainer='container:' + PROJECT.name)

    root = ET.Element('Scheme', LastUpgradeVersion='1600', version='1.7')
    build = ET.SubElement(root, 'BuildAction', parallelizeBuildables='YES', buildImplicitDependencies='YES')
    entries = ET.SubElement(build, 'BuildActionEntries')
    reference(ET.SubElement(entries, 'BuildActionEntry', buildForTesting='YES', buildForRunning='YES',
                            buildForProfiling='YES', buildForArchiving='YES', buildForAnalyzing='YES'))
    debugger = dict(selectedDebuggerIdentifier='Xcode.DebuggerFoundation.Debugger.LLDB',
                    selectedLauncherIdentifier='Xcode.DebuggerFoundation.Launcher.LLDB')
    test = ET.SubElement(root, 'TestAction', buildConfiguration='Debug', shouldUseLaunchSchemeArgsEnv='YES', **debugger)
    ET.SubElement(test, 'Testables')
    launch = ET.SubElement(root, 'LaunchAction', buildConfiguration='Debug', launchStyle='0',
                           useCustomWorkingDirectory='NO', ignoresPersistentStateOnLaunch='NO',
                           debugDocumentVersioning='YES', allowLocationSimulation='YES', **debugger)
    reference(ET.SubElement(launch, 'BuildableProductRunnable', runnableDebuggingMode='0'))
    profile = ET.SubElement(root, 'ProfileAction', buildConfiguration='Release', shouldUseLaunchSchemeArgsEnv='YES',
                            savedToolIdentifier='', useCustomWorkingDirectory='NO', debugDocumentVersioning='YES')
    reference(ET.SubElement(profile, 'BuildableProductRunnable', runnableDebuggingMode='0'))
    ET.SubElement(root, 'AnalyzeAction', buildConfiguration='Debug')
    ET.SubElement(root, 'ArchiveAction', buildConfiguration='Release', revealArchiveInOrganizer='YES')
    ET.indent(root)
    return ET.tostring(root, encoding='utf-8', xml_declaration=True) + b'\n'


if __name__ == '__main__':
    data = project()
    schemes = PROJECT / 'xcshareddata' / 'xcschemes'
    schemes.mkdir(parents=True, exist_ok=True)
    (PROJECT / 'project.pbxproj').write_text('// !$*UTF8*$!\n' + openstep(data) + '\n', encoding='utf-8')
    (schemes / (NAME + '.xcscheme')).write_bytes(scheme())
    print('Generated', PROJECT.name, 'and shared scheme', NAME)
