#write a function that finds the maximum in a list
def find_max(nums):
    if not nums:
        raise ValueError("List cannot be empty")

    max_val = nums[0]
    for num in nums[1:]:
        if num > max_val:
            max_val = num
    return max_val
