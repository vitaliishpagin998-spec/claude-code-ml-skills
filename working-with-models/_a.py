import sys
with open(sys.argv[1],"ab") as f:
 f.write(sys.stdin.buffer.read())