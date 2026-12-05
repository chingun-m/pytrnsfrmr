#write a function that finds the greatest common divisor of two numbers
def gcd_iterative(x, y):
    x, y = abs(x), abs(y)
    while y:
        x, y = y, x % y
    return x
