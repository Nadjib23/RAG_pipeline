from utils.utils import chunk_document, save_to_vectorstore
import logging
from langchain_core.documents import Document


logger = logging.getLogger(__name__)


print("*************** started testing ****************")

path = 'uploads/85fafc16-d972-4392-9acf-6215ac076117_Curriculum_Table_Master_of_Science_(M.Sc.)_Applied_Data_Science-.pdf'


docs = chunk_document(path)

#for idx, chunk in enumerate[Document](chunks) :
#    if idx <=5:
#        print(f'chunk : {idx} ==> {chunk}')


save_to_vectorstore(docs)





