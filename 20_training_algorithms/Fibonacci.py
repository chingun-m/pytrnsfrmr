#write a function that generates the first n Fibonacci numbers
def fibonacci(n):
    if n <= 0:
        return []

    sequence = []
    a, b = 0, 1
    for _ in range(n):
        sequence.append(a)
        a, b = b, a + b
    return sequence
