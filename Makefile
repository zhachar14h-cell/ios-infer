CXX := /usr/bin/clang++
CPPFLAGS := -Iinclude -Isrc
CXXFLAGS := -std=c++20 -Wall -Wextra -Werror -fobjc-arc
OPT_FLAGS := -O3 -MMD -MP
LDLIBS := -framework Foundation -framework Metal -framework ImageIO -framework CoreGraphics
PYTHON := python3

ENGINE := src/format.cpp src/io_streamer.cpp src/metal_context.mm \
          src/kernels.mm src/tokenizer.mm src/vision.mm \
          src/model.mm src/prefix_cache.cpp src/mtp_speculative.mm
BRIDGE_DIR := ios/Qwen4iOSApp
ENGINE_OBJECTS := $(patsubst src/%,build/cli/%.o,$(basename $(ENGINE)))
CLI_OBJECTS := $(ENGINE_OBJECTS) build/cli/cli_main.o
SERVER_OBJECTS := $(ENGINE_OBJECTS) build/cli/q4ios_server_worker.o

.PHONY: all cli server metal-check ios-check xcodeproj clean

all: cli

cli: build/q4ios-cli

server: build/q4ios-server

build/cli:
	mkdir -p $@

build:
	mkdir -p $@

$(CLI_OBJECTS) $(SERVER_OBJECTS): Makefile
build/cli/%.o: src/%.cpp | build/cli
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OPT_FLAGS) -c $< -o $@
build/cli/%.o: src/%.mm | build/cli
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OPT_FLAGS) -c $< -o $@
build/cli/q4ios_server_worker.o: tools/q4ios_server_worker.mm | build/cli
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OPT_FLAGS) -c $< -o $@
build/q4ios-cli: $(CLI_OBJECTS)
	$(CXX) $^ $(LDLIBS) -o $@
build/q4ios-server: $(SERVER_OBJECTS)
	$(CXX) $^ $(LDLIBS) -o $@

-include $(CLI_OBJECTS:.o=.d) build/cli/q4ios_server_worker.d

metal-check: | build
	@set -e; if xcrun --sdk macosx metal -v >/dev/null 2>&1; then \
		xcrun --sdk macosx metal -ffast-math -c src/shaders/qwen4_kernels.metal -o build/qwen4_kernels.air; \
		xcrun --sdk macosx metal -ffast-math -c src/shaders/qwen4_vision.metal -o build/qwen4_vision.air; \
		xcrun --sdk macosx metallib build/qwen4_kernels.air build/qwen4_vision.air -o build/qwen4_kernels.metallib; \
		echo 'PASS macosx Metal compile'; \
	else echo 'SKIP macosx Metal compile (metal unavailable)'; fi
	@set -e; if xcrun --sdk iphoneos metal -v >/dev/null 2>&1; then \
		xcrun --sdk iphoneos metal -target air64-apple-ios18.0 -ffast-math -c src/shaders/qwen4_kernels.metal \
			-o build/qwen4_kernels_ios.air; \
		xcrun --sdk iphoneos metal -target air64-apple-ios18.0 -ffast-math -c src/shaders/qwen4_vision.metal \
			-o build/qwen4_vision_ios.air; \
		xcrun --sdk iphoneos metallib build/qwen4_kernels_ios.air build/qwen4_vision_ios.air -o build/qwen4_kernels_ios.metallib; \
		echo 'PASS iphoneos Metal compile'; \
	else echo 'SKIP iphoneos Metal compile (metal unavailable)'; fi

ios-check: | build
	@set -e; for sdk in iphoneos iphonesimulator; do \
		if ! root=$$(xcrun --sdk $$sdk --show-sdk-path 2>/dev/null); then \
			echo "SKIP $$sdk compile (SDK unavailable)"; continue; \
		fi; \
		target=arm64-apple-ios18.0; if [ "$$sdk" = iphonesimulator ]; then target=$$target-simulator; fi; \
		mkdir -p build/$$sdk; \
		for src in $(ENGINE) $(BRIDGE_DIR)/EngineBridge.mm; do \
			xcrun --sdk $$sdk clang++ -target $$target -isysroot "$$root" $(CPPFLAGS) -I$(BRIDGE_DIR) \
				$(CXXFLAGS) -c $$src -o build/$$sdk/$$(basename $$src).o; \
		done; \
		if [ "$$sdk" = iphoneos ]; then \
			for version in 5 6; do \
				xcrun --sdk iphoneos swiftc -target $$target -sdk "$$root" \
					-import-objc-header $(BRIDGE_DIR)/Qwen4iOS-Bridging-Header.h -parse-as-library \
					-swift-version $$version -strict-concurrency=complete -warnings-as-errors \
					-typecheck $(BRIDGE_DIR)/ConversationStore.swift \
						$(BRIDGE_DIR)/Qwen4iOSApp.swift; \
				echo "PASS iphoneos Swift $$version typecheck"; \
			done; \
		fi; \
		echo "PASS $$sdk compile"; \
	done

xcodeproj:
	$(PYTHON) ios/generate_xcodeproj.py

clean:
	rm -rf build
