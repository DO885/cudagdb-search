import gdb # type: ignore
import re
import time

class CudagdbSearchContext():
    def __init__(self):
        self.global_function = ""
        self.device_functions = []
        self.modified_indices = {}

class CudagdbSearchCommand(gdb.Command):
    def __init__(self, context):
        super().__init__("cudagdb_search", gdb.COMMAND_USER)
        self.context = context

    def invoke(self, arg, from_tty):
        start_time = time.perf_counter()
        argv = gdb.string_to_argv(arg)
        if len(argv) < 2:
            print("Usage: cudagdb_search <kernel_name> <expression1> [<expression2> ...]")
            return
        cudagdb_search(argv[0], argv[1:], self.context)
        end_time = time.perf_counter()
        print(f"cudagdb_search completed in {end_time - start_time:.3f} seconds.")

class JumpToErrorCommand(gdb.Command):
    def __init__(self, context):
        super().__init__("jump_to_error", gdb.COMMAND_USER)
        self.context = context

    def invoke(self, arg, from_tty):
        argv = gdb.string_to_argv(arg)
        if len(argv) != 1:
            print("Usage: jump_to_error <expression>")
            return
        if not argv[0] in self.context.modified_indices:
            print(f"Expression '{argv[0]}' was not found among modified expressions.")
            return
        jump_to_error(self.context.modified_indices[argv[0]], self.context)

class ExecEvent:
    def __init__(self, func_name, is_entry):
        self.func_name = func_name
        self.is_entry = is_entry

    def __eq__(self, other):
        return self.func_name == other.func_name and self.is_entry == other.is_entry
    
    def __hash__(self):
        return hash((self.func_name, self.is_entry))
    
class ExecCounter:
    def __init__(self, target_index):
        self.target_index = target_index
        self.current_index = 0

    def move(self):
        if self.current_index == self.target_index:
            return True
        self.current_index += 1
        return False

class BinarySearch:
    def __init__(self, length):
        self.length = length
        self.before_index = 0
        self.after_index = 0
        self.mid_index = 0
        self.current_index = 0

    def start_search(self):
        self.before_index = 0
        self.after_index = self.length - 1
        self.mid_index = (self.before_index + self.after_index) // 2
        self.current_index = 0

    def update_search_range(self, is_before):
        if is_before:
            self.after_index = self.mid_index
        else:
            self.before_index = self.mid_index
        self.mid_index = (self.before_index + self.after_index) // 2
        self.current_index = 0

    def search_done(self):
        return self.after_index - self.before_index == 1
    
    def get_mid_index(self):
        return self.mid_index
    
    def get_before_index(self):
        return self.before_index

class RecordKernelEntryBreakpoint(gdb.Breakpoint):
    def __init__(self, func_name, exec_events):
        super().__init__(func_name)
        self.func_name = func_name
        self.exec_events = exec_events

    def stop(self):
        self.exec_events.append(ExecEvent(self.func_name, True))
        return True

class RecordKernelExitBreakpoint(gdb.Breakpoint):
    def __init__(self, address, func_name, exec_events):
        super().__init__(f"*{address}")
        self.func_name = func_name
        self.exec_events = exec_events

    def stop(self):
        self.exec_events.append(ExecEvent(self.func_name, False))
        return True

class RecordFunctionEntryBreakpoint(gdb.Breakpoint):
    def __init__(self, func_name, exec_events):
        super().__init__(func_name)
        self.func_name = func_name
        self.exec_events = exec_events

    def stop(self):
        self.exec_events.append(ExecEvent(self.func_name, True))
        return False

class RecordFunctionExitBreakpoint(gdb.Breakpoint):
    def __init__(self, address, func_name, exec_events):
        super().__init__(f"*{address}")
        self.func_name = func_name
        self.exec_events = exec_events

    def stop(self):
        self.exec_events.append(ExecEvent(self.func_name, False))
        return False
    
class CountKernelEntryBreakpoint(gdb.Breakpoint):
    def __init__(self, func_name, exec_counter):
        super().__init__(func_name)
        self.exec_counter = exec_counter

    def stop(self):
        self.exec_counter.move()
        return True
    
class CountFunctionEntryBreakpoint(gdb.Breakpoint):
    def __init__(self, func_name, exec_counter):
        super().__init__(func_name)
        self.exec_counter = exec_counter

    def stop(self):
        return self.exec_counter.move()
    
class CountFunctionExitBreakpoint(gdb.Breakpoint):
    def __init__(self, address, exec_counter):
        super().__init__(f"*{address}")
        self.exec_counter = exec_counter

    def stop(self):
        return self.exec_counter.move()
    
def extract_global_function_exit_addresses(global_function):
    output = gdb.execute(f"disassemble '{global_function}'", to_string=True)
    pattern = re.compile(r"^\s*(0x[0-9a-f]+).*?:\s+EXIT", re.MULTILINE)
    return pattern.findall(output)

def extract_device_functions_exit_addresses(device_functions):
    device_functions_exit_addresses = []
    for func in device_functions:
        output = gdb.execute(f"disassemble '{func}'", to_string=True)
        pattern = re.compile(r"^\s*(0x[0-9a-f]+).*?:\s+RET", re.MULTILINE)
        addresses = pattern.findall(output)
        device_functions_exit_addresses.append(addresses)
    return device_functions_exit_addresses

def cudagdb_search(kernel_name, expressions, context):
    gdb.execute("set pagination off")
    gdb.execute("set max-value-size unlimited")

    check_breakpoints = []
    check_breakpoints.append(gdb.Breakpoint(kernel_name))

    gdb.execute("run")

    context.global_function = gdb.newest_frame().function().name
    context.device_functions = []
    symtab = gdb.newest_frame().find_sal().symtab
    global_block = symtab.global_block()
    static_block = symtab.static_block()
    for symbol in global_block:
        if symbol.is_function and symbol.name != context.global_function:
            context.device_functions.append(symbol.name)
    for symbol in static_block:
        if symbol.is_function and symbol.name != context.global_function:
            context.device_functions.append(symbol.name)

    initial_values = []
    for expr in expressions:
        value = gdb.parse_and_eval(expr)
        value.fetch_lazy()
        initial_values.append(value)

    check_global_function_exit_addresses = extract_global_function_exit_addresses(context.global_function)

    for address in check_global_function_exit_addresses:
        check_breakpoints.append(gdb.Breakpoint(f"*{address}"))
    
    gdb.execute("continue")

    modified_expressions = []
    for i, expr in enumerate(expressions):
        current_value = gdb.parse_and_eval(expr)
        current_value.fetch_lazy()
        if str(current_value) != str(initial_values[i]):
            modified_expressions.append(expr)

    if not modified_expressions:
        print("No expressions were modified during kernel execution.")
        return
    
    print(f"Modified expressions: {modified_expressions}")

    for bp in check_breakpoints:
        bp.delete()

    exec_events = []
    
    record_breakpoints = []
    record_breakpoints.append(RecordKernelEntryBreakpoint(context.global_function, exec_events))

    gdb.execute("run")

    record_global_function_exit_addresses = extract_global_function_exit_addresses(context.global_function)
    record_device_functions_exit_addresses = extract_device_functions_exit_addresses(context.device_functions)
    for address in record_global_function_exit_addresses:
        record_breakpoints.append(RecordKernelExitBreakpoint(address, context.global_function, exec_events))
    for func in context.device_functions:
        record_breakpoints.append(RecordFunctionEntryBreakpoint(func, exec_events))
    for i, addresses in enumerate(record_device_functions_exit_addresses):
        func = context.device_functions[i]
        for address in addresses:
            record_breakpoints.append(RecordFunctionExitBreakpoint(address, func, exec_events))
    
    gdb.execute("continue")

    for bp in record_breakpoints:
        bp.delete()

    binary_search = BinarySearch(len(exec_events))
    context.modified_indices = {}
    for expr in modified_expressions:
        binary_search.start_search()
        while not binary_search.search_done():

            exec_counter = ExecCounter(binary_search.get_mid_index())

            search_breakpoints = []
            search_breakpoints.append(CountKernelEntryBreakpoint(context.global_function, exec_counter))
            gdb.execute("run")

            initial_value = gdb.parse_and_eval(expr)
            initial_value.fetch_lazy()

            search_device_functions_exit_addresses = extract_device_functions_exit_addresses(context.device_functions)
            for func in context.device_functions:
                search_breakpoints.append(CountFunctionEntryBreakpoint(func, exec_counter))
            for addresses in search_device_functions_exit_addresses:
                for address in addresses:
                    search_breakpoints.append(CountFunctionExitBreakpoint(address, exec_counter))

            gdb.execute("continue")

            outermost_frame = gdb.newest_frame()
            while outermost_frame.older():
                outermost_frame = outermost_frame.older()
            outermost_frame.select()

            current_value = gdb.parse_and_eval(expr)
            current_value.fetch_lazy()
            is_before = (str(current_value) != str(initial_value))
            binary_search.update_search_range(is_before)

            for bp in search_breakpoints:
                bp.delete()

        context.modified_indices[expr] = binary_search.get_before_index()

    event_counter = {}
    for i, event in enumerate(exec_events):
        if event not in event_counter:
            event_counter[event] = 0
        event_counter[event] += 1
        if event.is_entry:
            print(f">> {event.func_name} ({event_counter[event]})")
        else:
            print(f"<< {event.func_name} ({event_counter[event]})")
        for expr, index in context.modified_indices.items():
            if i == index:
                print(f"    Expression modified: {expr}")

def jump_to_error(modified_index, context):
    exec_counter = ExecCounter(modified_index)

    jump_breakpoints = []
    jump_breakpoints.append(CountKernelEntryBreakpoint(context.global_function, exec_counter))
    gdb.execute("run")

    jump_device_functions_exit_addresses = extract_device_functions_exit_addresses(context.device_functions)
    for func in context.device_functions:
        jump_breakpoints.append(CountFunctionEntryBreakpoint(func, exec_counter))
    for addresses in jump_device_functions_exit_addresses:
        for address in addresses:
            jump_breakpoints.append(CountFunctionExitBreakpoint(address, exec_counter))
    
    gdb.execute("continue")

    for bp in jump_breakpoints:
        bp.delete()

def main():
    cudagdb_search_context = CudagdbSearchContext()
    CudagdbSearchCommand(cudagdb_search_context)
    JumpToErrorCommand(cudagdb_search_context)

if __name__ == "__main__":
    main()