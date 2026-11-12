package gpu

import (
	"github.com/NVIDIA/go-nvml/pkg/nvml"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

type NvidiaGPUInstance struct {
	uuid        string
	device      nvml.Device
	totalMemory uint64
	freeMemory  uint64
	usedMemory  uint64
	jobs        []*workload.InferenceJob
}

func NewNvidiaGPUInstance() *NvidiaGPUInstance {
}

func (n *NvidiaGPUInstance) ListJobs() []*workload.InferenceJob {}

func (n *NvidiaGPUInstance) TotalMemory() uint64 {}

func (n *NvidiaGPUInstance) UsedMemory() uint64 {}

func (n *NvidiaGPUInstance) FreeMemory() uint64 {}
