bucket3 = 0
bucket5 = 0
print("Initial state -> 3L:", bucket3, "5L:", bucket5)
# Step 1
bucket5 = 5
print("Step 1 -> 3L:", bucket3, "5L:", bucket5)

# Step 2
bucket3 = 3
bucket5 = 2
print("Step 2 -> 3L:", bucket3, "5L:", bucket5)

# Step 3
bucket3 = 0
print("Step 3 -> 3L:", bucket3, "5L:", bucket5)

# Step 4
bucket3 = bucket5
bucket5 = 0
print("Step 4 -> 3L:", bucket3, "5L:", bucket5)

# Step 5
bucket5 = 5
print("Step 5 -> 3L:", bucket3, "5L:", bucket5)

# Step 6
bucket3 = 3
bucket5 = 4
print("Step 6 -> 3L:", bucket3, "5L:", bucket5)
bucket3 = 0
print("We got exactly 4 litres!")
print("Final state -> 3L:", bucket3, "5L:", bucket5)