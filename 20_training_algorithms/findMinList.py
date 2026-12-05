#write a function that finds the minimum in a list
def find_min(nums):
    if not nums:
        raise ValueError("List cannot be empty")

    min_val = nums[0]
    for num in nums[1:]:
        if num < min_val:
            min_val = num

    return min_val
