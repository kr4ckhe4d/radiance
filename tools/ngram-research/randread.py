# random O_DIRECT reads of `size` bytes inside [off, off+span) of a file, `qd` threads, `secs` seconds: reads/s
import os, sys, mmap, random, threading, time
path, off, span, size, qd, secs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
counts = [0] * qd; stop = time.time() + secs
def work(i):
    buf = mmap.mmap(-1, 4096); r = random.Random(i); n = 0
    while time.time() < stop:
        for _ in range(64):
            o = (off + r.randrange(span // size) * size) & ~511
            os.preadv(fd, [memoryview(buf)[:max(size, 512)]], o); n += 1
    counts[i] = n
ts = [threading.Thread(target=work, args=(i,)) for i in range(qd)]
[t.start() for t in ts]; [t.join() for t in ts]
print(f"{os.path.basename(path)[:40]} qd {qd} size {size}: {sum(counts)/secs:,.0f} reads/s")
