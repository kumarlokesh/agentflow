.PHONY: build test spec cover lint fmt vet clean all check release

BINARY_NAME := agentflow
BUILD_DIR   := bin
COVER_FILE  := coverage.out
GO          := go
GOFLAGS     := -race -count=1
LDFLAGS     := -s -w

# Build the CLI binary
build:
	@mkdir -p $(BUILD_DIR)
	$(GO) build -ldflags="$(LDFLAGS)" -o $(BUILD_DIR)/$(BINARY_NAME) ./cmd/agentflow

# Run all tests with race detector
test:
	$(GO) test $(GOFLAGS) ./...

# Validate trace fixtures and the encoder against the published JSON Schema
spec:
	cd docs/spec/conformance && $(GO) test -count=1 ./...

# Run tests with coverage
cover:
	$(GO) test -race -coverprofile=$(COVER_FILE) -covermode=atomic ./...
	$(GO) tool cover -func=$(COVER_FILE)
	@echo "---"
	@echo "HTML report: coverage.html"
	$(GO) tool cover -html=$(COVER_FILE) -o coverage.html

# Run linter
lint:
	golangci-lint run ./...

# Format code
fmt:
	gofmt -s -w .
	$(GO) mod tidy

# Run go vet
vet:
	$(GO) vet ./...

# Remove build artifacts
clean:
	rm -rf $(BUILD_DIR) $(COVER_FILE) coverage.html

# Prepare a release of every module: make release VERSION=v0.1.0
# (sets versions, runs every module's tests, prints the tag commands)
release:
	scripts/release.sh $(VERSION)

# Full check: format, vet, lint, test, spec conformance
check: fmt vet lint test spec

# Full pipeline: check + build
all: check build
