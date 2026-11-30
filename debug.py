PROFILE_GENERATION=False
PRINT_DEBUG=False

### TIMER
TIMER_STACK = []

from time import perf_counter

def timer_start(label):
    if PROFILE_GENERATION:
        TIMER_STACK.append((label, perf_counter()))
        print(f"{'-' * len(TIMER_STACK)} {label} START")
    
def timer_end():
    if PROFILE_GENERATION:
        label, start = TIMER_STACK.pop()
        print(f"{'-' * (len(TIMER_STACK) + 1)} {label} END: {(perf_counter() - start) * 1000:0.4f} ms")