package gpu

import (
	"log/slog"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

type NvidiaGPUController struct {
	nvml nvml.Interface
}

func NewNvidiaGPUController() (NvidiaGPUController, error) {
	nc := NvidiaGPUController{}
	i := nvml.New()
	if ret := i.Init(); ret != nvml.SUCCESS {
		return nc, ret
	}
	nc.nvml = i
	return nc, nil
}

func (nc NvidiaGPUController) GetInstances() ([]*NvidiaGPUInstance, error) {
	var instances []*NvidiaGPUInstance
	count, ret := nc.nvml.DeviceGetCount()
	if ret != nvml.SUCCESS {
		return nil, ret
	}
	for i := 0; i < count; i++ {
		device, ret := nc.nvml.DeviceGetHandleByIndex(i)
		if ret != nvml.SUCCESS {
			slog.Warn("failed to get NVIDIA device handle by index.", "index", i, "reason", ret.String())
			continue
		}
		instance := NewNvidiaGPUInstance(device)
		instances = append(instances, instance)
	}
	return instances, nil
}

func (nc NvidiaGPUController) Close() error {
	if ret := nc.nvml.Shutdown(); ret != nvml.SUCCESS {
		return ret
	}
	return nil
}

type NvidiaGPUInstance struct {
	uuid   string
	device nvml.Device
	jobs   []*workload.InferenceJob
}

func NewNvidiaGPUInstance(device nvml.Device) *NvidiaGPUInstance {
	n := &NvidiaGPUInstance{
		device: device,
		jobs:   make([]*workload.InferenceJob, 0),
	}
	uuid, ret := device.GetUUID()
	if ret != nvml.SUCCESS {
		slog.Warn("failed to fetch NVIDIA GPU UUID, continuing without UUID", "reason", ret.String())
		return n
	}
	n.uuid = uuid
	return n
}

func (n *NvidiaGPUInstance) GetUUID() string {
	return n.uuid
}

func (n *NvidiaGPUInstance) ListJobs() []*workload.InferenceJob {
	return n.jobs
}

func (n *NvidiaGPUInstance) TotalMemory() (uint64, error) {
	info, err := n.getMemoryInfo()
	if err != nil {
		return 0, err
	}
	return info.Total, nil
}

func (n *NvidiaGPUInstance) UsedMemory() (uint64, error) {
	info, err := n.getMemoryInfo()
	if err != nil {
		return 0, err
	}
	return info.Used, nil
}

func (n *NvidiaGPUInstance) FreeMemory() (uint64, error) {
	info, err := n.getMemoryInfo()
	if err != nil {
		return 0, err
	}
	return info.Free, nil
}

func (n *NvidiaGPUInstance) AddJob(job *workload.InferenceJob) error {
	// TODO: Add the actual logic to add a job to the GPU
	n.jobs = append(n.jobs, job)
	return nil
}

func (n *NvidiaGPUInstance) getMemoryInfo() (nvml.Memory_v2, error) {
	info, ret := n.device.GetMemoryInfo_v2()
	if ret != nvml.SUCCESS {
		return info, ret
	}
	return info, nil
}
