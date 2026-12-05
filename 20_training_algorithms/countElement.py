#write a function that counts an element
def count_element(items, target):
    count = 0
    for item in items:
        if item == target:
            count += 1
    return count
print(count_element(["hey", "hi", "hello", "yo", "wsp"], 'wsp'))
