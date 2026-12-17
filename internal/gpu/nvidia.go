package gpu

import (
	"log/slog"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
)

type NvidiaGPUController struct {
	nvml      nvml.Interface
	instances map[string]Instance
}

func NewNvidiaGPUController() (*NvidiaGPUController, error) {
	nc := &NvidiaGPUController{
		instances: make(map[string]Instance),
	}
	i := nvml.New()
	if ret := i.Init(); ret != nvml.SUCCESS {
		return nc, ret
	}
	nc.nvml = i
	return nc, nil
}

func (nc *NvidiaGPUController) GetInstances() ([]Instance, error) {
	var instances []Instance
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
		uuid, ret := device.GetUUID()
		if ret != nvml.SUCCESS {
			return instances, ret
		}
		instance, ok := nc.instances[uuid]
		if !ok {
			instance = NewNvidiaGPUInstance(device)
			nc.instances[uuid] = instance
		}
		instances = append(instances, instance)
	}
	return instances, nil
}

func (nc *NvidiaGPUController) Close() error {
	if ret := nc.nvml.Shutdown(); ret != nvml.SUCCESS {
		return ret
	}
	return nil
}

type NvidiaGPUInstance struct {
	uuid   string
	device nvml.Device
}

func NewNvidiaGPUInstance(device nvml.Device) *NvidiaGPUInstance {
	n := &NvidiaGPUInstance{
		device: device,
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

func (n *NvidiaGPUInstance) getMemoryInfo() (nvml.Memory_v2, error) {
	info, ret := n.device.GetMemoryInfo_v2()
	if ret != nvml.SUCCESS {
		return info, ret
	}
	return info, nil
}
