"""Linux-only evaluation of a restricted Python subset in a disposable process.

The untrusted interpreter starts with an empty environment except the locale
and a hidden GPU. It reads the source as inert bytes, then closes descriptors,
enters an empty root, drops privileges, and installs a default-kill syscall
filter before parsing or compiling any submitted source. The parent accepts
only a dedicated success exit status and receives no test values or stdout.
Workflows have two additional pipe operations for explicitly brokered requests.
The OS isolation is mandatory. Python name checks reduce accidental benchmark
interference but are not an OS security boundary.
"""

import os
import sys
import time

_MAX_BYTES = 128 * 1024
_CODES = {"pass": 91, "fail": 92, "format": 93, "error": 94, "resource": 95}
_STATUS = {v: k for k, v in _CODES.items()}


def _isolate(seconds, *, ipc=False):
    """Single-threaded, freshly exec'd worker only. Fail closed on any error."""
    import ctypes as c
    import math
    import resource

    libc = c.CDLL(None, use_errno=True)
    sec = c.CDLL("libseccomp.so.2", use_errno=True)
    sec.seccomp_init.argtypes = (c.c_uint32,)
    sec.seccomp_init.restype = c.c_void_p
    sec.seccomp_load.argtypes = (c.c_void_p,)
    sec.seccomp_release.argtypes = (c.c_void_p,)
    sec.seccomp_release.restype = None
    sec.seccomp_syscall_resolve_name.argtypes = (c.c_char_p,)
    sec.seccomp_rule_add_array.argtypes = (
        c.c_void_p,
        c.c_uint32,
        c.c_int,
        c.c_uint,
        c.c_void_p,
    )

    class Comparison(c.Structure):
        _fields_ = [
            ("arg", c.c_uint),
            ("op", c.c_int),
            ("mask", c.c_uint64),
            ("value", c.c_uint64),
        ]

    def prctl(option, value):
        if libc.prctl(option, value, 0, 0, 0) != 0:
            raise OSError(c.get_errno(), "prctl")

    def cap(kind, value):
        _, hard = resource.getrlimit(kind)
        if hard != resource.RLIM_INFINITY:
            value = min(value, hard)
        resource.setrlimit(kind, (value, value))

    if os.geteuid() != 0 or os.stat(".").st_uid != 0 or os.listdir("."):
        raise PermissionError("empty root required")
    cap(resource.RLIMIT_CORE, 0)
    cap(resource.RLIMIT_FSIZE, 0)
    cap(resource.RLIMIT_CPU, max(1, math.ceil(seconds)))
    cap(resource.RLIMIT_STACK, 8 * 2**20)
    cap(resource.RLIMIT_AS, 256 * 2**20)
    cap(resource.RLIMIT_NPROC, 0)
    cap(resource.RLIMIT_MEMLOCK, 0)
    if ipc:
        import stat

        if not all(stat.S_ISFIFO(os.fstat(fd).st_mode) for fd in (0, 1)):
            raise PermissionError("workflow requires dedicated pipes")
    # Popen uses close_fds, leaving just the three standard descriptors.
    os.closerange(2 if ipc else 0, 3)
    cap(resource.RLIMIT_NOFILE, 0)
    os.chroot(".")
    os.chdir("/")
    prctl(38, 1)  # PR_SET_NO_NEW_PRIVS
    prctl(8, 0)  # PR_SET_KEEPCAPS
    uid = 65534
    os.setgroups([])
    os.setresgid(uid, uid, uid)
    os.setresuid(uid, uid, uid)
    prctl(4, 0)  # PR_SET_DUMPABLE
    if os.getresuid() != (uid,) * 3 or os.getresgid() != (uid,) * 3 or os.getgroups():
        raise PermissionError("privilege drop failed")

    kill, allow = 0x80000000, 0x7FFF0000
    ctx = sec.seccomp_init(kill)
    if not ctx:
        raise RuntimeError("seccomp init")

    def permit(name, condition=None):
        nr = sec.seccomp_syscall_resolve_name(name.encode("ascii"))
        arg = c.byref(condition) if condition is not None else None
        if nr < 0 or sec.seccomp_rule_add_array(
            ctx, allow, nr, int(condition is not None), arg
        ):
            raise RuntimeError("seccomp rule")

    try:
        for name in (
            "brk",
            "munmap",
            "mremap",
            "madvise",
            "rt_sigreturn",
            "futex",
            "clock_gettime",
            "getrandom",
            "exit_group",
        ):
            permit(name)
        # SCMP_CMP_MASKED_EQ. The executable permission bit must be zero.
        permit("mmap", Comparison(2, 7, 4, 0))
        if ipc:
            # SCMP_CMP_EQ on argument zero limits each direction to its own pipe.
            permit("read", Comparison(0, 4, 0, 0))
            permit("write", Comparison(0, 4, 1, 0))
        if sec.seccomp_load(ctx) != 0:
            raise RuntimeError("seccomp load")
    finally:
        sec.seccomp_release(ctx)


def _preload():
    import ast
    import builtins
    import importlib
    import types
    import warnings

    warnings.simplefilter("ignore", SyntaxWarning)

    libraries = {}
    names = (
        "array bisect cmath collections collections.abc copy datetime decimal fractions "
        "functools hashlib heapq itertools math numbers operator random re statistics string "
        "typing unicodedata __future__"
    )
    for name in names.split():
        lib = importlib.import_module(name)
        keys = getattr(lib, "__all__", vars(lib))
        libraries[name] = {
            key: getattr(lib, key)
            for key in keys
            if not key.startswith("_")
            and key
            not in {
                "attrgetter",
                "methodcaller",
                "Formatter",
                "get_type_hints",
                "breakpoint",
            }
            and not isinstance(getattr(lib, key), types.ModuleType)
        }
    # A data-only sys facade covers numeric and object-size benchmark tasks.
    libraries["sys"] = {"maxsize": sys.maxsize, "getsizeof": sys.getsizeof}
    libraries["hashlib"] = {
        name: libraries["hashlib"][name]
        for name in (
            "sha1",
            "sha224",
            "sha256",
            "sha384",
            "sha512",
            "md5",
            "blake2b",
            "blake2s",
        )
    }
    builtin_names = (
        "abs all any ascii bin bool bytearray bytes callable chr complex dict divmod "
        "enumerate filter float format frozenset hash hex int isinstance issubclass "
        "iter len list map max min next object oct ord pow range repr reversed round "
        "set slice sorted str sum tuple zip property staticmethod classmethod super "
        "__build_class__ Exception ArithmeticError AssertionError AttributeError "
        "IndexError KeyError LookupError NameError OverflowError RuntimeError "
        "StopIteration TypeError ValueError ZeroDivisionError NotImplementedError"
    )
    safe = {k: getattr(builtins, k) for k in builtin_names.split()}
    # Compile and execute only in dictionaries containing these explicit builtins.
    safe.update({"type": lambda x: type(x), "print": lambda *a, **kw: None})
    safe["eval"] = _numeric_expression
    return ast, types, libraries, safe


def _numeric_expression(text):
    """Interpret arithmetic literals only, without Python expression execution."""
    import ast
    import operator

    if type(text) is not str or len(text) > 4096:
        raise ValueError("expected a short arithmetic expression")
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    def compute(node):
        if type(node) is ast.Constant and type(node.value) in (int, float):
            return node.value
        if type(node) is ast.UnaryOp and type(node.op) in (ast.UAdd, ast.USub):
            value = compute(node.operand)
            return value if type(node.op) is ast.UAdd else -value
        if type(node) is ast.BinOp and type(node.op) in ops:
            left, right = compute(node.left), compute(node.right)
            if type(node.op) is ast.Pow and abs(right) > 4096:
                raise ValueError("oversized exponent")
            result = ops[type(node.op)](left, right)
            if type(result) is int and result.bit_length() > 65536:
                raise ValueError("oversized result")
            return result
        raise ValueError("only arithmetic is supported")

    return compute(ast.parse(text.strip(), mode="eval").body)


def _namespace(runtime):
    _, types, libraries, safe = runtime
    modules = {}
    for name, items in libraries.items():
        mod = types.ModuleType(name)
        mod.__dict__.update(items)
        modules[name] = mod
    modules["collections"].abc = modules["collections.abc"]

    def limited_import(name, globals=None, locals=None, fromlist=(), level=0):
        if (
            level
            or name not in modules
            or any(
                item.startswith("_") or item not in modules[name].__dict__
                for item in (fromlist or ())
                if item != "*"
            )
        ):
            raise ImportError("unsupported import")
        return modules[name if fromlist else name.partition(".")[0]]

    builtins = {**safe, "__import__": limited_import}
    return {"__builtins__": builtins, "__name__": "submission"}


def _parse(source, runtime):
    ast, _, libraries, _ = runtime
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            alias.name not in libraries for alias in node.names
        ):
            raise ValueError("unsupported module")
        if isinstance(node, ast.ImportFrom) and (
            node.level or node.module not in libraries
        ):
            raise ValueError("unsupported module")
        if (
            isinstance(node, ast.Attribute)
            and node.attr != "__contains__"
            and node.attr.startswith(("_", "gi_", "f_", "tb_", "cr_", "ag_", "co_"))
        ):
            raise ValueError("private attribute")
        if (
            isinstance(node, ast.Name)
            and node.id.startswith("__")
            and node.id != "__name__"
        ):
            raise ValueError("private name")
        if (
            isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name.startswith("__")
            and node.name not in ("__init__", "__lt__")
        ):
            raise ValueError("private definition")
    return tree


def _evaluate(code, tests, runtime):
    ast, _, _, safe = runtime
    checked = 0

    def observed():
        nonlocal checked
        checked += 1

    class CountAssertions(ast.NodeTransformer):
        def visit_Assert(self, node):
            tick = ast.Expr(ast.Call(ast.Name("__checked", ast.Load()), [], []))
            return [node, ast.copy_location(tick, node)]

    try:
        candidate = _parse(code, runtime)
        harness = _parse(tests, runtime)
        names = {n.id for n in ast.walk(harness) if isinstance(n, ast.Name)}
        # A benchmark can deliberately request a function named like a builtin.
        # Only allow that collision when the tests call that single function.
        calls = {
            n.func.id
            for n in ast.walk(harness)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        defined = {n.name for n in candidate.body if isinstance(n, ast.FunctionDef)}
        submission = compile(
            candidate, "<candidate>", "exec", dont_inherit=True, optimize=0
        )
        harness = ast.fix_missing_locations(CountAssertions().visit(harness))
        check = compile(harness, "<checks>", "exec", dont_inherit=True, optimize=0)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return "format"
    env = _namespace(runtime)
    try:
        exec(submission, env)  # noqa: S102 - isolated worker only
        scope = _namespace(runtime)
        exported = {
            k: v
            for k, v in env.items()
            if k in names
            and not k.startswith("__")
            and (k not in safe or (calls == {k} and k in defined))
        }
        if not any(callable(v) for v in exported.values()):
            return "format"
        scope.update(exported)
        scope["__checked"] = observed
        exec(check, scope)  # noqa: S102 - isolated worker only
        return "pass" if checked else "format"
    except MemoryError:
        return "resource"
    except BaseException:  # noqa: BLE001 - no submitted exception counts as success
        return "fail"


def _worker():
    # Do not use an exception printer or interpreter teardown after loading a submission.
    finish = os._exit
    status = "error"
    try:
        if not (sys.flags.isolated and sys.flags.no_site and not sys.flags.optimize):
            raise RuntimeError("unsafe interpreter flags")
        length = int(sys.argv[2])
        seconds = float(sys.argv[3])
        runtime = _preload()
        raw = sys.stdin.buffer.read(2 * _MAX_BYTES + 1)
        if not 0 < length <= _MAX_BYTES or not 0 < len(raw) - length <= _MAX_BYTES:
            raise ValueError("invalid input sizes")
        _isolate(seconds)
        status = _evaluate(raw[:length].decode(), raw[length:].decode(), runtime)
    except BaseException:  # noqa: BLE001 - diagnostic output is forbidden
        status = "error"
    finish(_CODES[status])


def run_tests(code: str, tests: str, timeout: float = 3.0) -> dict:
    """Run paired candidate and official checks, returning only the verdict and timing."""
    import math
    import signal
    import subprocess
    import tempfile

    start = time.monotonic()

    def result(status):
        return {
            "passed": status == "pass",
            "status": status,
            "elapsed": time.monotonic() - start,
        }

    if sys.platform != "linux" or os.geteuid() != 0:
        return result("error")
    if not all(isinstance(s, str) and 0 < len(s) <= _MAX_BYTES for s in (code, tests)):
        return result("format")
    if (
        type(timeout) not in (int, float)
        or not 0 < timeout <= 30
        or not math.isfinite(timeout)
    ):
        return result("format")
    try:
        solution = code.encode()
        harness = tests.encode()
    except UnicodeError:
        return result("format")
    if max(len(solution), len(harness)) > _MAX_BYTES:
        return result("format")
    try:
        with (
            tempfile.TemporaryDirectory(prefix="cert-eval-", dir="/tmp") as jail,
            subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-B",
                    os.path.abspath(__file__),
                    "--worker",
                    str(len(solution)),
                    str(timeout),
                ],
                cwd=jail,
                env={"LC_ALL": "C.UTF-8", "CUDA_VISIBLE_DEVICES": ""},
                close_fds=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ) as proc,
        ):
            try:
                proc.communicate(
                    solution + harness,
                    timeout=max(0, timeout - (time.monotonic() - start)),
                )
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                return result("timeout")
            rc = proc.returncode
    except OSError:
        return result("error")
    if rc in (-signal.SIGKILL, -signal.SIGXCPU):
        return result("timeout")
    if rc == -signal.SIGSYS:
        return result("restricted")
    return result(_STATUS.get(rc, "error"))


# Workflows use a different child mode with two anonymous pipes. The parent
# treats every incoming byte as untrusted, even after validating Python syntax.
_WORKFLOW_OK = 96


def _send(fd, tag, text):
    if type(text) is not str or len(text) > _MAX_BYTES:
        raise ValueError("invalid IPC value")
    payload = text.encode("utf-8")
    if len(payload) > _MAX_BYTES:
        raise ValueError("oversized IPC value")
    buf = memoryview(tag + len(payload).to_bytes(4, "big") + payload)
    while buf:
        n = os.write(fd, buf)
        if n <= 0:
            raise EOFError
        buf = buf[n:]


def _receive(fd, allowed):
    def exact(n):
        buf = bytearray()
        while len(buf) < n:
            part = os.read(fd, n - len(buf))
            if not part:
                raise EOFError
            buf.extend(part)
        return bytes(buf)

    header = exact(5)
    tag = header[:1]
    size = int.from_bytes(header[1:], "big")
    if tag not in allowed or size > _MAX_BYTES:
        raise ValueError("invalid IPC header")
    return tag, exact(size).decode("utf-8")


def _workflow_child():
    finish = os._exit
    try:
        if not (sys.flags.isolated and sys.flags.no_site and not sys.flags.optimize):
            raise RuntimeError("unsafe interpreter flags")
        runtime = _preload()
        # Blocking IPC time does not count toward CPU seconds.
        _isolate(5, ipc=True)
        _, source = _receive(0, b"C")
        _, task = _receive(0, b"Q")

        def llm(prompt):
            _send(1, b"L", prompt)
            return _receive(0, b"R")[1]

        def test(code, assertions):
            _send(1, b"T", code)
            _send(1, b"S", assertions)
            return _receive(0, b"R")[1] == "1"

        env = _namespace(runtime)
        body = compile(
            _parse(source, runtime), "<planner>", "exec", dont_inherit=True, optimize=0
        )
        exec(body, env)  # noqa: S102 - only after isolation
        env.update(llm=llm, test=test)
        _send(1, b"A", env["solve"](task))
    except BaseException:  # noqa: BLE001 - never expose child exception content
        finish(_CODES["error"])
    finish(_WORKFLOW_OK)


def _call(invoke, args, deadline):
    """Bound the wait even when an external inference callback stalls."""
    import contextvars
    import queue
    import threading

    result = queue.Queue(maxsize=1)

    def perform():
        try:
            value = invoke(*args)
        except Exception:  # noqa: BLE001 - do not transmit callback exceptions
            value = None
        result.put(value)

    context = contextvars.copy_context()
    if time.monotonic() >= deadline:
        raise TimeoutError
    threading.Thread(target=context.run, args=(perform,), daemon=True).start()
    try:
        return result.get(timeout=max(0, deadline - time.monotonic()))
    except queue.Empty:
        raise TimeoutError from None


def _broker(proc, code, task, invoke, deadline, max_calls):
    reader = proc.stdout.fileno()
    writer = proc.stdin.fileno()
    _send(writer, b"C", code)
    _send(writer, b"Q", task)
    tests = 2
    while True:
        tag, text = _receive(reader, b"LTA")
        if tag == b"A":
            rc = proc.wait(timeout=max(0, deadline - time.monotonic()))
            if rc != _WORKFLOW_OK or os.read(reader, 1):
                raise ValueError("invalid workflow termination")
            return text
        if tag == b"L":
            if max_calls <= 0 or len(text) > 12000:
                raise ValueError("invalid model request")
            max_calls -= 1
            response = _call(invoke, ("llm", text), deadline)
        else:
            if tests <= 0:
                raise ValueError("test budget exhausted")
            tests -= 1
            _, assertions = _receive(reader, b"S")
            ok = _call(invoke, ("test", text, assertions), deadline)
            if type(ok) is not bool:
                raise ValueError("invalid test reply")
            response = "1" if ok else "0"
        _send(writer, b"R", response)


def run_workflow(
    code: str, task: str, invoke, timeout: float = 1200, max_calls: int = 5
) -> dict:
    """Execute solve(task) with only bounded text requests to a trusted broker.

    Pass a public task description only. The parent's test callback must sandbox
    the two submitted strings with run_tests, without appending private tests.
    A deadline terminates the child and the wait. An external callback already
    in progress may finish later and must have its own cancellation policy.
    """
    import math
    import signal
    import subprocess
    import tempfile
    import threading

    start = time.monotonic()

    def result(status, answer=""):
        return {"status": status, "answer": answer, "elapsed": time.monotonic() - start}

    if (
        sys.platform != "linux"
        or os.geteuid() != 0
        or not callable(invoke)
        or type(max_calls) is not int
        or max_calls < 0
        or type(timeout) not in (int, float)
        or not 0 < timeout <= threading.TIMEOUT_MAX
        or not math.isfinite(timeout)
        or not all(type(s) is str and len(s) <= _MAX_BYTES for s in (code, task))
    ):
        return result("error")
    deadline = start + timeout
    try:
        with (
            tempfile.TemporaryDirectory(prefix="cert-flow-", dir="/tmp") as jail,
            subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-B",
                    os.path.abspath(__file__),
                    "--workflow",
                ],
                cwd=jail,
                env={"LC_ALL": "C.UTF-8", "CUDA_VISIBLE_DEVICES": ""},
                close_fds=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            ) as proc,
        ):
            timer = threading.Timer(max(0, deadline - time.monotonic()), proc.kill)
            timer.daemon = True
            try:
                timer.start()
                answer = _broker(proc, code, task, invoke, deadline, max_calls)
            except (TimeoutError, subprocess.TimeoutExpired):
                return result("timeout")
            except (ValueError, EOFError, OSError, RuntimeError):
                if time.monotonic() >= deadline or proc.poll() in (
                    -signal.SIGKILL,
                    -signal.SIGXCPU,
                ):
                    return result("timeout")
                return result("error")
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    except OSError:
        return result("error")
    if time.monotonic() > deadline:
        return result("timeout")
    return result("ok", answer)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        _worker()
    elif sys.argv[1:] == ["--workflow"]:
        _workflow_child()
