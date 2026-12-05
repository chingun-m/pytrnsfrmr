#write a function that returns the sum of numbers from 1 to given number
def find_sum(n):
    sum = 0
    for i in range(1, n + 1):
        sum += i
    return sum
