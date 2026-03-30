"""
MongoDB Database Manager for Medical Image Analysis System
Handles all database operations for storing patient data, analysis results, and medical reports.
"""

import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Any
import pymongo
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
import logging

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MONGODB_CONFIG

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MedicalImageDatabase:
    """
    MongoDB Database Manager for Medical Image Analysis System
    
    Features:
    - Patient record management
    - Medical image analysis storage
    - Report generation and retrieval
    - Audit logging
    - User management
    """
    
    def __init__(self):
        """Initialize database connection"""
        self.client = None
        self.db = None
        self.connected = False
        self.connect()
    
    def connect(self):
        """Establish connection to MongoDB"""
        try:
            # Choose connection method (local or Atlas)
            if MONGODB_CONFIG.get("use_atlas", False):
                connection_string = MONGODB_CONFIG["atlas_uri"]
            else:
                connection_string = f"mongodb://{MONGODB_CONFIG['host']}:{MONGODB_CONFIG['port']}/"
            
            # Connect to MongoDB
            self.client = MongoClient(
                connection_string,
                serverSelectionTimeoutMS=MONGODB_CONFIG["server_selection_timeout"],
                connectTimeoutMS=MONGODB_CONFIG["connection_timeout"],
                maxPoolSize=MONGODB_CONFIG["max_pool_size"]
            )
            
            # Test connection
            self.client.server_info()
            
            # Select database
            self.db = self.client[MONGODB_CONFIG["database"]]
            
            # Create indexes for better performance
            self._create_indexes()
            
            self.connected = True
            logger.info(f"✅ Connected to MongoDB database: {MONGODB_CONFIG['database']}")
            
        except (ConnectionFailure, ServerSelectionTimeoutError) as e:
            logger.error(f"❌ Failed to connect to MongoDB: {str(e)}")
            self.connected = False
    
    def _create_indexes(self):
        """Create indexes for collections"""
        try:
            # Patients collection indexes
            patients = self.db[MONGODB_CONFIG["collections"]["patients"]]
            patients.create_index("patient_id", unique=True)
            patients.create_index("created_at")
            
            # Analyses collection indexes
            analyses = self.db[MONGODB_CONFIG["collections"]["analyses"]]
            analyses.create_index("analysis_id", unique=True)
            analyses.create_index("patient_id")
            analyses.create_index("timestamp")
            
            # Reports collection indexes
            reports = self.db[MONGODB_CONFIG["collections"]["reports"]]
            reports.create_index("report_id", unique=True)
            reports.create_index("analysis_id")
            
            logger.info("✅ Database indexes created successfully")
            
        except Exception as e:
            logger.warning(f"⚠️ Index creation warning: {str(e)}")
    
    def is_connected(self) -> bool:
        """Check if database is connected"""
        return self.connected
    
    # ============================================================================
    # PATIENT MANAGEMENT
    # ============================================================================
    
    def add_patient(self, patient_data: Dict) -> str:
        """
        Add a new patient record
        
        Args:
            patient_data: Dictionary containing patient information
                {
                    "patient_id": "unique_id",
                    "name": "John Doe",
                    "age": 45,
                    "gender": "Male",
                    "medical_history": "...",
                    "contact": "..."
                }
        
        Returns:
            patient_id: Unique patient identifier
        """
        try:
            collection = self.db[MONGODB_CONFIG["collections"]["patients"]]
            
            # Add timestamp
            patient_data["created_at"] = datetime.now()
            patient_data["updated_at"] = datetime.now()
            
            # Insert patient
            result = collection.insert_one(patient_data)
            
            logger.info(f"✅ Patient added: {patient_data.get('patient_id')}")
            return patient_data["patient_id"]
            
        except Exception as e:
            logger.error(f"❌ Error adding patient: {str(e)}")
            raise
    
    def get_patient(self, patient_id: str) -> Optional[Dict]:
        """Get patient record by ID"""
        try:
            collection = self.db[MONGODB_CONFIG["collections"]["patients"]]
            patient = collection.find_one({"patient_id": patient_id})
            return patient
            
        except Exception as e:
            logger.error(f"❌ Error retrieving patient: {str(e)}")
            return None
    
    def update_patient(self, patient_id: str, update_data: Dict) -> bool:
        """Update patient record"""
        try:
            collection = self.db[MONGODB_CONFIG["collections"]["patients"]]
            
            # Add update timestamp
            update_data["updated_at"] = datetime.now()
            
            result = collection.update_one(
                {"patient_id": patient_id},
                {"$set": update_data}
            )
            
            return result.modified_count > 0
            
        except Exception as e:
            logger.error(f"❌ Error updating patient: {str(e)}")
            return False
    
    def get_all_patients(self, limit: int = 100) -> List[Dict]:
        """Get all patients (with limit)"""
        try:
            collection = self.db[MONGODB_CONFIG["collections"]["patients"]]
            patients = list(collection.find().sort("created_at", -1).limit(limit))
            return patients
            
        except Exception as e:
            logger.error(f"❌ Error retrieving patients: {str(e)}")
            return []
    
    # ============================================================================
    # MEDICAL ANALYSIS MANAGEMENT
    # ============================================================================
    
    def save_analysis(self, analysis_data: Dict) -> str:
        """
        Save medical image analysis result
        
        Args:
            analysis_data: Dictionary containing analysis information
                {
                    "analysis_id": "unique_id",
                    "patient_id": "patient_id",
                    "image_path": "path/to/image",
                    "modality": "X-Ray",
                    "prediction": "Pneumonia",
                    "confidence": 0.95,
                    "model_used": "ResNet50",
                    "findings": "...",
                    "recommendations": "..."
                }
        
        Returns:
            analysis_id: Unique analysis identifier
        """
        try:
            collection = self.db[MONGODB_CONFIG["collections"]["analyses"]]
            
            # Add timestamp
            analysis_data["timestamp"] = datetime.now()
            analysis_data["status"] = "completed"
            
            # Insert analysis
            result = collection.insert_one(analysis_data)
            
            logger.info(f"✅ Analysis saved: {analysis_data.get('analysis_id')}")
            return analysis_data["analysis_id"]
            
        except Exception as e:
            logger.error(f"❌ Error saving analysis: {str(e)}")
            raise
    
    def get_analysis(self, analysis_id: str) -> Optional[Dict]:
        """Get analysis by ID"""
        try:
            collection = self.db[MONGODB_CONFIG["collections"]["analyses"]]
            analysis = collection.find_one({"analysis_id": analysis_id})
            return analysis
            
        except Exception as e:
            logger.error(f"❌ Error retrieving analysis: {str(e)}")
            return None
    
    def get_patient_analyses(self, patient_id: str) -> List[Dict]:
        """Get all analyses for a specific patient"""
        try:
            collection = self.db[MONGODB_CONFIG["collections"]["analyses"]]
            analyses = list(
                collection.find({"patient_id": patient_id})
                .sort("timestamp", -1)
            )
            return analyses
            
        except Exception as e:
            logger.error(f"❌ Error retrieving patient analyses: {str(e)}")
            return []
    
    def get_recent_analyses(self, limit: int = 50) -> List[Dict]:
        """Get recent analyses"""
        try:
            collection = self.db[MONGODB_CONFIG["collections"]["analyses"]]
            analyses = list(
                collection.find()
                .sort("timestamp", -1)
                .limit(limit)
            )
            return analyses
            
        except Exception as e:
            logger.error(f"❌ Error retrieving recent analyses: {str(e)}")
            return []
    
    # ============================================================================
    # MEDICAL REPORT MANAGEMENT
    # ============================================================================
    
    def save_report(self, report_data: Dict) -> str:
        """Save medical report"""
        try:
            collection = self.db[MONGODB_CONFIG["collections"]["reports"]]
            
            # Add timestamp
            report_data["generated_at"] = datetime.now()
            
            # Insert report
            result = collection.insert_one(report_data)
            
            logger.info(f"✅ Report saved: {report_data.get('report_id')}")
            return report_data["report_id"]
            
        except Exception as e:
            logger.error(f"❌ Error saving report: {str(e)}")
            raise
    
    def get_report(self, report_id: str) -> Optional[Dict]:
        """Get report by ID"""
        try:
            collection = self.db[MONGODB_CONFIG["collections"]["reports"]]
            report = collection.find_one({"report_id": report_id})
            return report
            
        except Exception as e:
            logger.error(f"❌ Error retrieving report: {str(e)}")
            return None
    
    # ============================================================================
    # AUDIT LOGGING
    # ============================================================================
    
    def log_action(self, action_data: Dict):
        """Log user actions for audit trail"""
        try:
            collection = self.db[MONGODB_CONFIG["collections"]["audit_logs"]]
            
            action_data["timestamp"] = datetime.now()
            collection.insert_one(action_data)
            
        except Exception as e:
            logger.error(f"❌ Error logging action: {str(e)}")
    
    # ============================================================================
    # STATISTICS AND ANALYTICS
    # ============================================================================
    
    def get_statistics(self) -> Dict:
        """Get database statistics"""
        try:
            stats = {
                "total_patients": self.db[MONGODB_CONFIG["collections"]["patients"]].count_documents({}),
                "total_analyses": self.db[MONGODB_CONFIG["collections"]["analyses"]].count_documents({}),
                "total_reports": self.db[MONGODB_CONFIG["collections"]["reports"]].count_documents({}),
                "recent_analyses": self.db[MONGODB_CONFIG["collections"]["analyses"]].count_documents({
                    "timestamp": {"$gte": datetime.now().replace(hour=0, minute=0, second=0)}
                })
            }
            return stats
            
        except Exception as e:
            logger.error(f"❌ Error getting statistics: {str(e)}")
            return {}
    
    def get_analysis_by_modality(self) -> Dict:
        """Get analysis count by modality"""
        try:
            collection = self.db[MONGODB_CONFIG["collections"]["analyses"]]
            pipeline = [
                {"$group": {"_id": "$modality", "count": {"$sum": 1}}},
                {"$sort": {"count": -1}}
            ]
            results = list(collection.aggregate(pipeline))
            return {item["_id"]: item["count"] for item in results}
            
        except Exception as e:
            logger.error(f"❌ Error getting modality statistics: {str(e)}")
            return {}
    
    # ============================================================================
    # CLEANUP AND MAINTENANCE
    # ============================================================================
    
    def close(self):
        """Close database connection"""
        if self.client:
            self.client.close()
            logger.info("🔒 MongoDB connection closed")
            self.connected = False


# ============================================================================
# SINGLETON INSTANCE
# ============================================================================

# Create singleton instance
_db_instance = None

def get_database() -> MedicalImageDatabase:
    """Get singleton database instance"""
    global _db_instance
    if _db_instance is None:
        _db_instance = MedicalImageDatabase()
    return _db_instance


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def test_connection():
    """Test database connection"""
    db = get_database()
    if db.is_connected():
        print("✅ Database connection successful!")
        stats = db.get_statistics()
        print(f"📊 Statistics: {stats}")
        return True
    else:
        print("❌ Database connection failed!")
        return False


if __name__ == "__main__":
    # Test the database connection
    test_connection()
