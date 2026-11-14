package gpu

import "github.com/lokeshMudhalvan/Max-AI/internal/workload"

// Represents a single GPU instance
type Instance interface {
	// Returns the GPU instance's UUID
	GetUUID() string
	// List the inference jobs running in the GPU instance
	ListJobs() []*workload.InferenceJob
	// List the total memory capacity of the GPU instance
	TotalMemory() (uint64, error)
	// List the unused memory capacity of the GPU instance
	FreeMemory() (uint64, error)
	// List the used memory capacity of the GPU instance
	UsedMemory() (uint64, error)
	// Adds an InferenceJob to GPU instance
	AddJob(*workload.InferenceJob) error
}
