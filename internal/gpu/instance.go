package gpu

import "github.com/lokeshMudhalvan/Max-AI/internal/workload"

// Represents a single GPU instance
type Instance interface {
	// List the inference jobs running in the GPU instance
	ListJobs() []*workload.InferenceJob
	// List the total memory capacity of the GPU instance
	TotalMemory() uint64
	// List the unused memory capacity of the GPU instance
	FreeMemory() uint64
	// List the used memory capacity of the GPU instance
	UsedMemory() uint64
}
