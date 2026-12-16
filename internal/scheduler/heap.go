package scheduler

import "github.com/lokeshMudhalvan/Max-AI/internal/workload"

type modelPriority struct {
	model string
	score int
}

func newModelPriority(model string, score int) modelPriority {
	return modelPriority{
		model: model,
		score: score,
	}
}

type modelPriorityQueue []modelPriority

func (m modelPriorityQueue) Len() int {
	return len(m)
}

func (m modelPriorityQueue) Less(i int, j int) bool {
	return m[i].score < m[j].score
}

func (m modelPriorityQueue) Swap(i int, j int) {
	m[i], m[j] = m[j], m[i]
}

func (m *modelPriorityQueue) Push(x any) {
	*m = append(*m, x.(modelPriority))
}

func (m *modelPriorityQueue) Pop() any {
	n := *m
	length := len(n)
	mp := n[length-1]
	n[length-1] = modelPriority{}
	*m = n[:length-1]
	return mp
}

type jobPriorityQueue []*workload.InferenceJob

func (jq jobPriorityQueue) Len() int {
	return len(jq)
}

// Max heap implementation
func (jq jobPriorityQueue) Less(i int, j int) bool {
	return int(jq[i].Priority) > int(jq[j].Priority)
}

func (jq jobPriorityQueue) Swap(i int, j int) {
	jq[i], jq[j] = jq[j], jq[i]
}

func (jq *jobPriorityQueue) Push(x any) {
	*jq = append(*jq, x.(*workload.InferenceJob))
}

func (jq *jobPriorityQueue) Pop() any {
	n := *jq
	length := len(n)
	job := n[length-1]
	n[length-1] = nil
	*jq = n[:length-1]
	return job
}
