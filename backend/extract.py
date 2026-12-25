"""Bounded text-only extraction in a short-lived subprocess."""
import sys,io,zipfile,logging
from defusedxml.ElementTree import fromstring
logging.disable(logging.CRITICAL)
def extract(data,ext):
    if ext=='.txt':
        t=data.decode('utf-8-sig')
        if any(ord(c)<32 and c not in '\r\n\t\f' for c in t):raise ValueError
    elif ext=='.docx':
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if len(z.infolist())>500 or sum(i.file_size for i in z.infolist())>12000000:raise ValueError
            if any('vba' in i.lower() for i in z.namelist()) or '[Content_Types].xml' not in z.namelist():raise ValueError
            doc=fromstring(z.read('word/document.xml'))
            ns='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
            t='\n'.join(''.join(el.text or '' for el in p.iter(ns+'t')) for p in doc.iter(ns+'p'))
    elif ext=='.pdf' and data.startswith(b'%PDF-'):
        from pypdf import PdfReader
        from pypdf import overwrite_configuration
        overwrite_configuration(zlib_maximum_output_length=8000000)
        reader=PdfReader(io.BytesIO(data),strict=True)
        if reader.is_encrypted or len(reader.pages)>40:raise ValueError
        parts=[]
        for page in reader.pages:
            parts.append(page.extract_text() or '')
            if sum(map(len,parts))>50000:raise ValueError
        t='\n'.join(parts)
    else:raise ValueError
    if not t.strip():raise EOFError
    if len(t)>50000:raise OverflowError
    return t
if __name__=='__main__':
    try:sys.stdout.buffer.write(extract(sys.stdin.buffer.read(2097153),sys.argv[1]).encode())
    except EOFError:sys.exit(2)
    except OverflowError:sys.exit(3)
    except Exception:sys.exit(1)
