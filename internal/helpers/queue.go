package helpers

import "errors"

var ErrQueueEmpty = errors.New("queue is empty")

type Queue[T any] struct {
	items []T
}

func NewQueue[T any]() *Queue[T] {
	return &Queue[T]{
		items: make([]T, 0),
	}
}

func (q *Queue[T]) Enqueue(ele T) {
	q.items = append(q.items, ele)
}

func (q *Queue[T]) Dequeue() (T, error) {
	var zero T

	if q.isEmpty() {
		return zero, ErrQueueEmpty
	}
	ele := q.items[0]
	q.items[0] = zero
	q.items = q.items[1:]
	return ele, nil
}

func (q *Queue[T]) isEmpty() bool {
	return len(q.items) == 0
}

func (q *Queue[T]) Size() int {
	return len(q.items)
}

func (q *Queue[T]) Peek() (T, error) {
	var zero T

	if q.isEmpty() {
		return zero, ErrQueueEmpty
	}

	return q.items[0], nil
}
